"""Mask -> LLM -> optional unmask orchestration."""

from __future__ import annotations

import base64
import logging
import os
import re
import tempfile
import uuid
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

from backend.admin.settings import (
    ADMIN_RUNTIME_SETTINGS_KEY,
    ALLOWED_PII_LABELS,
    CHAT_RETENTION_BOUNDS,
    PROBABILITY_THRESHOLD_BOUNDS,
    RISK_SCORE_THRESHOLD_BOUNDS,
    build_admin_settings_defaults,
    normalize_admin_runtime_settings,
)
from backend.llm.google_ai_studio_client import (
    GOOGLE_DEFAULT_MODEL,
    GoogleAIStudioClient,
)
from backend.llm.langchain_chat_runner import LangChainChatRunner
from backend.llm.openrouter_client import DEFAULT_MODEL, OpenRouterClient
from backend.privacy.mask_unmask import apply_mask, unmask_text
from backend.storage.conversation_store import (
    DEFAULT_AUDIT_EVENTS_LIMIT,
    DEFAULT_CHAT_RETENTION_HOURS,
    ConversationStore,
)
from backend.storage.session_store import SessionStore, StoredMessage
from src.extract.router import FileExtraction, extract_attachments
from src.pii.gliner_mask import GlinerPIIMasker
from src.risk.business_classifier import (
    SafeFallbackBusinessClassifier,
    build_local_classifier,
    estimate_pii_score,
    risk_action_for_score,
)
from src.risk.prompt_injection_classifier import (
    SafeFallbackPromptInjectionClassifier,
    build_local_prompt_injection_classifier,
)
from src.risk.policy import load_policy
from src.sensitive.secrets import redact_secrets


LOGGER = logging.getLogger(__name__)

MASKED_SYSTEM_PROMPT = (
    "You will receive text with anonymized placeholders like <name1>, <email2>. "
    "Do NOT guess real values. Keep placeholders unchanged."
)
PLACEHOLDER_PATTERN = re.compile(r"^<([A-Z_]+)_(\d+)>$")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _model_provider(model: str) -> str:
    raw = (model or "").strip().lower()
    if raw.startswith("google/") or raw.startswith("gemini-"):
        return "google_ai_studio"
    return "openrouter"


def _sanitize_filename(raw_name: str, fallback_index: int) -> str:
    cleaned = Path(raw_name or "").name.strip()
    if cleaned:
        return cleaned
    return f"attachment_{fallback_index}.bin"


def _decode_attachment_blob(content_base64: str) -> bytes:
    if not content_base64:
        return b""
    try:
        return base64.b64decode(content_base64, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid attachment base64 payload.") from exc


def _summarize_pii(pii_entities: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for entity in pii_entities:
        label = entity.get("type")
        if isinstance(label, str) and label:
            counts[label] += 1
    return dict(counts)


def _normalize_entity(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _replace_placeholders(text: str, remap: Dict[str, str]) -> str:
    updated = text
    for source in sorted(remap.keys(), key=len, reverse=True):
        updated = updated.replace(source, remap[source])
    return updated


def _compose_model_input(
    *,
    masked_prompt: str,
    masked_attachment_chunks: List[Dict[str, str]],
    attachment_count: int,
    max_chars: int,
    max_chunks: int,
) -> Tuple[str, Dict[str, Any]]:
    if not masked_attachment_chunks:
        return masked_prompt, {
            "attachments_included": 0,
            "attachments_provided": attachment_count,
            "truncated_for_size": False,
            "truncated_for_chunk_limit": False,
        }

    parts: List[str] = ["[PROMPT]", masked_prompt or "(empty)", "", "[ATTACHMENTS_MASKED]"]
    truncated_for_size = False
    truncated_for_chunk_limit = False
    included = 0

    for idx, chunk in enumerate(masked_attachment_chunks):
        if idx >= max_chunks:
            truncated_for_chunk_limit = True
            break
        source = str(chunk.get("source", "unknown"))
        location = str(chunk.get("location", "unknown"))
        text = str(chunk.get("text", ""))
        block = f"[{idx + 1}] source={source} location={location}\n{text}"

        candidate_parts = parts + ["", block]
        candidate = "\n".join(candidate_parts)
        if len(candidate) > max_chars:
            truncated_for_size = True
            break

        parts = candidate_parts
        included += 1

    if truncated_for_chunk_limit:
        parts.extend(
            [
                "",
                f"... additional attachment chunks omitted due to limit ({max_chunks}).",
            ]
        )
    elif truncated_for_size:
        parts.extend(
            [
                "",
                f"... additional attachment chunks omitted due to size limit ({max_chars} chars).",
            ]
        )

    return "\n".join(parts), {
        "attachments_included": included,
        "attachments_provided": attachment_count,
        "truncated_for_size": truncated_for_size,
        "truncated_for_chunk_limit": truncated_for_chunk_limit,
    }


def _collect_extraction_failures(extractions: List[FileExtraction]) -> List[dict]:
    failures: List[dict] = []
    for item in extractions:
        if item.status not in {"ok", "partial", "truncated"}:
            failures.append(
                {
                    "file": item.file,
                    "status": item.status,
                    "warnings": item.warnings,
                }
            )
    return failures


def _load_prompt_injection_classifier(models_dir: Path):
    force_cuda = _env_flag("DLP_FORCE_CUDA", False)
    model_dir = models_dir / "prompt_injection_model"
    try:
        classifier = build_local_prompt_injection_classifier(
            model_dir,
            force_cuda=force_cuda,
        )
        LOGGER.info(
            "Prompt-injection classifier loaded from local path %s (device=%s)",
            model_dir,
            classifier.loaded_device,
        )
        return classifier
    except Exception as exc:
        LOGGER.warning(
            "Failed to load local prompt-injection classifier at %s (%s). Using safe fallback.",
            model_dir,
            exc,
        )
        if force_cuda:
            raise
        fallback = SafeFallbackPromptInjectionClassifier()
        fallback.load()
        return fallback


def _load_business_classifier(models_dir: Path):
    force_cuda = _env_flag("DLP_FORCE_CUDA", False)
    model_dir = models_dir / "deberta_zeroshot"
    try:
        classifier = build_local_classifier(
            model_dir,
            force_cuda=force_cuda,
        )
        LOGGER.info(
            "Business classifier loaded from local path %s (device=%s)",
            model_dir,
            classifier.loaded_device,
        )
        return classifier
    except Exception as exc:
        LOGGER.warning(
            "Failed to load local business classifier at %s (%s). Using safe fallback.",
            model_dir,
            exc,
        )
        if force_cuda:
            raise
        fallback = SafeFallbackBusinessClassifier()
        fallback.load()
        return fallback


def _extract_attachments(attachments: List[Dict[str, Any]], policy: Dict[str, Any]) -> List[FileExtraction]:
    if not attachments:
        return []

    with tempfile.TemporaryDirectory(prefix="masked_llm_attachments_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        used_names: set[str] = set()

        for idx, item in enumerate(attachments, start=1):
            name = _sanitize_filename(str(item.get("name", "")), idx)
            if name in used_names:
                stem = Path(name).stem
                suffix = Path(name).suffix
                name = f"{stem}_{idx}{suffix}"
            used_names.add(name)

            content_base64 = item.get("content_base64")
            inline_text = item.get("text")
            blob: bytes | None = None
            if isinstance(content_base64, str) and content_base64.strip():
                blob = _decode_attachment_blob(content_base64.strip())
            elif isinstance(inline_text, str):
                blob = inline_text.encode("utf-8")

            if blob is None:
                continue
            (tmp_root / name).write_bytes(blob)

        if not any(tmp_root.iterdir()):
            return []

        return extract_attachments(tmp_root, policy)


class MaskedLLMFlow:
    """Server-side masked LLM workflow with TTL handoff and persistent history."""

    def __init__(
        self,
        *,
        models_dir: str | Path = "models",
        policy_path: str | Path = "configs/policy.yml",
        ttl_seconds: int = 1800,
        openrouter_client: OpenRouterClient | None = None,
        google_ai_studio_client: GoogleAIStudioClient | None = None,
        store: SessionStore | None = None,
        conversation_store: ConversationStore | None = None,
        chat_runner: LangChainChatRunner | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.force_cuda = _env_flag("DLP_FORCE_CUDA", False)
        # Keep local model loading offline-safe; does not block outbound LLM API calls.
        self.absolute_offline = _env_flag("DLP_ABSOLUTE_OFFLINE", True)
        if self.absolute_offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

        self.policy = load_policy(policy_path)
        self.openrouter_client = openrouter_client or OpenRouterClient()
        self.google_ai_studio_client = google_ai_studio_client or GoogleAIStudioClient()
        self.store = store or SessionStore(
            ttl_seconds=ttl_seconds,
            db_path=os.getenv("DLP_SESSION_DB_PATH", "data/session_state.db"),
            persist_enabled=_env_flag("DLP_PERSIST_MASKED_DEBUG", False),
            persist_dir=os.getenv("DLP_PERSIST_DIR", "backend/storage/messages"),
            persist_masked_only=not _env_flag("DLP_PERSIST_INCLUDE_MASK_MAP", False),
        )
        self.conversation_store = conversation_store or ConversationStore(
            os.getenv("DLP_CHAT_DB_PATH", "data/chat_history.db")
        )
        self.chat_runner = chat_runner or LangChainChatRunner()
        self.max_model_input_chars = int(os.getenv("DLP_MAX_MODEL_INPUT_CHARS", "18000"))
        self.max_attachment_chunks = int(os.getenv("DLP_MAX_ATTACHMENT_CHUNKS", "40"))
        self.admin_settings_defaults = build_admin_settings_defaults(
            default_enabled_pii_labels=self.policy["pii"]["labels"],
            prompt_injection_label_threshold=float(os.getenv("DLP_PROMPT_INJECTION_LABEL_THRESHOLD", "0.5")),
            prompt_attack_block_threshold=float(os.getenv("DLP_PROMPT_ATTACK_BLOCK_THRESHOLD", "0.80")),
            combined_block_threshold=int(round(float(os.getenv("DLP_RISK_BLOCK_THRESHOLD", "80")))),
            outbound_llm_enabled=not _env_flag("DLP_BLOCK_OUTBOUND_LLM", False),
        )
        self._runtime_settings_updated_at: str | None = None
        self._runtime_admin_settings = self._load_runtime_admin_settings()
        self.masker = GlinerPIIMasker(
            model_name_or_path=self.policy["pii"]["gliner_model"],
            labels=self._runtime_admin_settings["enabled_pii_labels"],
            debug=False,
            force_cuda=self.force_cuda,
        )
        self.business_classifier = _load_business_classifier(self.models_dir)
        self.prompt_injection_classifier = _load_prompt_injection_classifier(self.models_dir)

    def _load_runtime_admin_settings(self) -> Dict[str, Any]:
        raw_settings, updated_at = self.conversation_store.ensure_json_setting(
            ADMIN_RUNTIME_SETTINGS_KEY,
            self.admin_settings_defaults,
        )
        normalized = normalize_admin_runtime_settings(
            raw_settings,
            defaults=self.admin_settings_defaults,
        )
        if normalized != raw_settings:
            updated_at = self.conversation_store.set_json_setting(ADMIN_RUNTIME_SETTINGS_KEY, normalized)
        self._runtime_settings_updated_at = updated_at
        return normalized

    def _apply_runtime_admin_settings(self, settings: Dict[str, Any]) -> None:
        self._runtime_admin_settings = deepcopy(settings)
        if hasattr(self, "masker"):
            self.masker.set_labels(list(settings["enabled_pii_labels"]))

    def current_admin_settings(self) -> Dict[str, Any]:
        current = deepcopy(self._runtime_admin_settings)
        current["chat_retention_hours"] = self.conversation_store.get_chat_retention_hours()
        return current

    @staticmethod
    def _classification_decision(classification: Dict[str, Any] | None) -> str:
        raw_value = ""
        if classification:
            raw_value = str(classification.get("decision") or classification.get("action") or "")
        return raw_value.strip().upper()

    def _record_inspection_audit_event(self, record: StoredMessage) -> None:
        decision = self._classification_decision(record.classification)
        if decision not in {"REVIEW", "BLOCK"}:
            return
        reason_code = "combined_risk_review" if decision == "REVIEW" else "combined_risk_block"
        self.conversation_store.record_audit_event(
            event_type=decision,
            stage="inspect",
            reason_code=reason_code,
            message_id=record.message_id,
            conversation_id=self._record_conversation_id(record),
            content_masked=record.masked_prompt,
            risk_score=float(record.risk_score),
            labels=record.labels,
            classification=record.classification,
            reasons=record.reasons,
        )

    def _record_chat_block_audit_event(
        self,
        *,
        record: StoredMessage,
        reason_code: str,
        provider: str,
        model: str,
        classification_updates: Dict[str, Any] | None = None,
        reasons: List[str] | None = None,
    ) -> None:
        audit_classification = dict(record.classification)
        if classification_updates:
            audit_classification.update(classification_updates)
        self.conversation_store.record_audit_event(
            event_type="BLOCK",
            stage="chat",
            reason_code=reason_code,
            message_id=record.message_id,
            conversation_id=self._record_conversation_id(record),
            content_masked=record.masked_prompt,
            risk_score=float(record.risk_score),
            labels=record.labels,
            classification=audit_classification,
            reasons=reasons if reasons is not None else record.reasons,
            provider=provider,
            model=model,
        )

    def _admin_settings_metadata(self) -> Dict[str, Any]:
        _, chat_retention_updated_at = self.conversation_store.get_json_setting(
            "chat_retention_hours",
            DEFAULT_CHAT_RETENTION_HOURS,
        )
        return {
            "allowed_pii_labels": list(ALLOWED_PII_LABELS),
            "defaults": {
                "chat_retention_hours": DEFAULT_CHAT_RETENTION_HOURS,
                **deepcopy(self.admin_settings_defaults),
            },
            "bounds": {
                "chat_retention_hours": dict(CHAT_RETENTION_BOUNDS),
                "prompt_injection_label_threshold": dict(PROBABILITY_THRESHOLD_BOUNDS),
                "prompt_attack_block_threshold": dict(PROBABILITY_THRESHOLD_BOUNDS),
                "business_thresholds": dict(RISK_SCORE_THRESHOLD_BOUNDS),
                "combined_thresholds": dict(RISK_SCORE_THRESHOLD_BOUNDS),
            },
            "updated_at": {
                "chat_retention_hours": chat_retention_updated_at,
                "runtime_settings": self._runtime_settings_updated_at,
            },
        }

    def get_admin_settings(self, *, session_email: str) -> Dict[str, Any]:
        cleanup = self.conversation_store.purge_expired_conversations()
        return {
            "session": {
                "authenticated": True,
                "email": session_email,
            },
            "settings": self.current_admin_settings(),
            "metadata": self._admin_settings_metadata(),
            "deleted_count": cleanup["deleted_count"],
            "deleted_conversation_ids": cleanup["deleted_conversation_ids"],
        }

    def list_admin_audit_events(
        self,
        *,
        event_type: str | None = None,
        limit: int = DEFAULT_AUDIT_EVENTS_LIMIT,
    ) -> Dict[str, Any]:
        return self.conversation_store.list_audit_events(event_type=event_type, limit=limit)

    def update_admin_settings(self, *, session_email: str, settings: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(settings)
        if "chat_retention_hours" not in payload:
            raise ValueError("chat_retention_hours is required.")
        chat_retention_hours = int(payload.pop("chat_retention_hours"))
        normalized = normalize_admin_runtime_settings(
            payload,
            defaults=self.admin_settings_defaults,
        )
        self.conversation_store.set_chat_retention_hours(chat_retention_hours)
        self._runtime_settings_updated_at = self.conversation_store.set_json_setting(
            ADMIN_RUNTIME_SETTINGS_KEY,
            normalized,
        )
        self._apply_runtime_admin_settings(normalized)
        cleanup = self.conversation_store.purge_expired_conversations()
        return {
            "session": {
                "authenticated": True,
                "email": session_email,
            },
            "settings": self.current_admin_settings(),
            "metadata": self._admin_settings_metadata(),
            "deleted_count": cleanup["deleted_count"],
            "deleted_conversation_ids": cleanup["deleted_conversation_ids"],
        }

    def runtime_status(self) -> Dict[str, Any]:
        cuda_available = False
        cuda_device_name: str | None = None
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                cuda_device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_available = False
            cuda_device_name = None

        return {
            "force_cuda": self.force_cuda,
            "cuda_available": cuda_available,
            "cuda_device_name": cuda_device_name,
            "masker": self.masker.runtime_info(),
            "business_classifier": {
                "device": getattr(self.business_classifier, "loaded_device", "unknown"),
                "model_name": getattr(self.business_classifier, "loaded_model_name", None),
            },
            "prompt_injection_classifier": {
                "device": getattr(self.prompt_injection_classifier, "loaded_device", "unknown"),
                "model_name": getattr(self.prompt_injection_classifier, "loaded_model_name", None),
            },
            "pending_messages": self.store.runtime_stats(),
            "admin_settings": self.current_admin_settings(),
        }

    @staticmethod
    def _resolve_conversation_id(
        conversation_id: str | None = None,
        session_id: str | None = None,
    ) -> str | None:
        return conversation_id or session_id

    @staticmethod
    def _record_conversation_id(record: StoredMessage) -> str | None:
        return record.conversation_id or record.session_id

    def list_conversations(self) -> List[Dict[str, Any]]:
        return self.conversation_store.list_conversations()

    def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        conversation = self.conversation_store.get_conversation(conversation_id)
        if conversation is None:
            raise KeyError(f"Unknown conversation_id: {conversation_id}")
        return conversation

    def get_conversation_settings(self) -> Dict[str, Any]:
        settings = self.conversation_store.get_settings()
        cleanup = self.conversation_store.purge_expired_conversations()
        return {
            **settings,
            "deleted_count": cleanup["deleted_count"],
            "deleted_conversation_ids": cleanup["deleted_conversation_ids"],
        }

    def update_conversation_settings(self, *, chat_retention_hours: int) -> Dict[str, Any]:
        settings = self.conversation_store.set_chat_retention_hours(chat_retention_hours)
        cleanup = self.conversation_store.purge_expired_conversations()
        return {
            **settings,
            "deleted_count": cleanup["deleted_count"],
            "deleted_conversation_ids": cleanup["deleted_conversation_ids"],
        }

    def delete_conversation(self, conversation_id: str) -> Dict[str, Any]:
        deleted = self.conversation_store.delete_conversation(conversation_id)
        if not deleted:
            raise KeyError(f"Unknown conversation_id: {conversation_id}")
        return {
            "ok": True,
            "deleted": True,
            "conversation_id": conversation_id,
        }

    def _persist_turn(
        self,
        *,
        record: StoredMessage,
        assistant_content: str,
        assistant_status: str,
        provider: str,
        model: str,
        usage: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        summary = self.conversation_store.persist_turn(
            conversation_id=self._record_conversation_id(record),
            user_content=record.masked_prompt,
            assistant_content=assistant_content,
            assistant_status=assistant_status,
            risk_score=float(record.risk_score),
            labels=record.labels,
            classification=record.classification,
            reasons=record.reasons,
            provider=provider,
            model=model,
            usage=usage,
        )
        record.conversation_id = str(summary["id"])
        record.session_id = record.session_id or record.conversation_id
        return summary

    def _risk_analysis(
        self,
        *,
        prompt_text: str,
        masked_prompt_for_model: str,
        prompt_pii_entities: List[Dict[str, Any]],
        prompt_mask_map: Dict[str, str],
        attachments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        _ = prompt_text
        runtime_settings = deepcopy(self._runtime_admin_settings)
        extractions = _extract_attachments(attachments, self.policy)
        masked_chunk_records: List[Dict[str, Any]] = []
        chunk_pii_entities: List[Dict[str, Any]] = []
        additional_mask_map: Dict[str, str] = {}
        entity_to_placeholder: Dict[Tuple[str, str], str] = {}
        placeholder_counters: Dict[str, int] = defaultdict(int)

        for placeholder, original in prompt_mask_map.items():
            match = PLACEHOLDER_PATTERN.match(placeholder)
            if not match:
                continue
            label = match.group(1)
            index = int(match.group(2))
            placeholder_counters[label] = max(placeholder_counters[label], index)
            entity_to_placeholder[(label, _normalize_entity(original))] = placeholder

        for entity in prompt_pii_entities:
            label = str(entity.get("type", ""))
            original = str(entity.get("text", ""))
            placeholder = str(entity.get("placeholder", ""))
            if not label or not original or not placeholder:
                continue
            entity_to_placeholder[(label, _normalize_entity(original))] = placeholder

        for extracted in extractions:
            for chunk in extracted.chunks:
                masked_chunk_text, _, chunk_entities, _ = apply_mask(
                    chunk.text,
                    masker=self.masker,
                )
                local_placeholder_remap: Dict[str, str] = {}
                for entity in chunk_entities:
                    label = str(entity.get("type", ""))
                    original = str(entity.get("text", ""))
                    local_placeholder = str(entity.get("placeholder", ""))
                    if not label or not original or not local_placeholder:
                        continue

                    normalized = _normalize_entity(original)
                    key = (label, normalized)
                    target_placeholder = entity_to_placeholder.get(key)
                    if target_placeholder is None:
                        while True:
                            placeholder_counters[label] += 1
                            candidate = f"<{label}_{placeholder_counters[label]}>"
                            existing_value = prompt_mask_map.get(candidate) or additional_mask_map.get(candidate)
                            if existing_value is None or existing_value == original:
                                target_placeholder = candidate
                                break
                        entity_to_placeholder[key] = target_placeholder
                        if target_placeholder not in prompt_mask_map:
                            additional_mask_map[target_placeholder] = original
                    local_placeholder_remap[local_placeholder] = target_placeholder

                masked_chunk_text = _replace_placeholders(masked_chunk_text, local_placeholder_remap)
                masked_chunk_redacted, _ = redact_secrets(masked_chunk_text)
                masked_chunk_records.append(
                    {
                        "source": chunk.file,
                        "location": chunk.location,
                        "text": masked_chunk_redacted,
                    }
                )
                chunk_pii_entities.extend(chunk_entities)

        pii_type_counts: Dict[str, int] = defaultdict(int)
        for label, count in _summarize_pii(prompt_pii_entities).items():
            pii_type_counts[label] += count
        for label, count in _summarize_pii(chunk_pii_entities).items():
            pii_type_counts[label] += count
        pii_total = int(sum(pii_type_counts.values()))

        model_chunks: List[Dict[str, str]] = [
            {
                "source": "prompt.txt",
                "location": "prompt:body",
                "text": masked_prompt_for_model,
            }
        ]
        model_chunks.extend(
            [
                {
                    "source": item["source"],
                    "location": item["location"],
                    "text": item["text"],
                }
                for item in masked_chunk_records
            ]
        )

        masked_text_for_classifier = "\n\n".join(
            item["text"] for item in model_chunks if isinstance(item.get("text"), str) and item["text"]
        )
        prompt_entity_scores = [entity.get("score") for entity in prompt_pii_entities]
        chunk_entity_scores = [entity.get("score") for entity in chunk_pii_entities]
        pii_score = estimate_pii_score(
            entity_scores=[*prompt_entity_scores, *chunk_entity_scores],
            pii_total=pii_total,
        )
        classifier_output = self.business_classifier.analyze_text(
            masked_text=masked_text_for_classifier,
            pii_score=pii_score,
            thresholds=runtime_settings["business_thresholds"],
        )
        prompt_injection_output = self.prompt_injection_classifier.analyze_text(masked_text_for_classifier)
        prompt_attack_probability = float(prompt_injection_output["prompt_attack_probability"])
        prompt_attack_label = str(prompt_injection_output["prompt_attack_label"])
        business_probability = float(classifier_output["business_probability"])
        combined_risk_probability = max(business_probability, prompt_attack_probability)
        combined_risk_score = int(round(combined_risk_probability * 100.0))
        combined_action = risk_action_for_score(
            combined_risk_score,
            runtime_settings["combined_thresholds"],
        )
        extraction_failures = _collect_extraction_failures(extractions)

        labels = [combined_action, str(classifier_output["top_label"])]
        if prompt_attack_probability >= runtime_settings["prompt_injection_label_threshold"]:
            labels.append("PROMPT_INJECTION")
        reasons = [
            f"aggregation=max(business_probability,prompt_attack_probability)={combined_risk_probability:.3f}",
            f"pii_score={float(classifier_output['pii_score']):.3f}",
            f"business_probability={business_probability:.3f}",
            f"prompt_attack_probability={prompt_attack_probability:.3f}",
            f"top_label={classifier_output['top_label']}",
            f"prompt_attack_label={prompt_attack_label}",
        ]

        return {
            "risk_score": combined_risk_score,
            "labels": labels,
            "classification": {
                "decision": combined_action,
                "action": combined_action,
                "top_label": classifier_output["top_label"],
                "business_probability": business_probability,
                "label_probabilities": classifier_output["label_probabilities"],
                "prompt_attack_probability": prompt_attack_probability,
                "prompt_attack_label": prompt_attack_label,
                "prompt_attack_label_probabilities": prompt_injection_output["prompt_attack_label_probabilities"],
                "business_action": classifier_output["action"],
                "business_risk_score": classifier_output["risk_score"],
                "aggregation_method": "max_business_prompt_attack",
            },
            "reasons": reasons,
            "metrics": {
                "pii_type_counts": dict(pii_type_counts),
                "pii_total": pii_total,
                "pii_score": classifier_output["pii_score"],
                "business_probability": business_probability,
                "prompt_attack_probability": prompt_attack_probability,
                "combined_risk_probability": combined_risk_probability,
                "files_scanned": len(extractions) + 1,
                "files_with_failures": len(extraction_failures),
            },
            "masked_attachment_chunks": masked_chunk_records,
            "attachment_mask_map": additional_mask_map,
        }

    def inspect(
        self,
        *,
        prompt_text: str,
        attachments: List[Dict[str, Any]] | None = None,
        conversation_id: str | None = None,
        session_id: str | None = None,
    ) -> Dict[str, Any]:
        prompt = prompt_text or ""
        attachment_payload = attachments or []
        resolved_conversation_id = self._resolve_conversation_id(
            conversation_id=conversation_id,
            session_id=session_id,
        )

        masked_prompt, mask_map, pii_entities_raw, redaction_summary = apply_mask(
            prompt,
            attachments=attachment_payload,
            masker=self.masker,
        )
        masked_prompt_for_model, secret_redaction_counts = redact_secrets(masked_prompt)
        redaction_summary["secret_redaction_counts"] = secret_redaction_counts

        pii_entities_public: List[Dict[str, Any]] = [
            {
                "type": entity["type"],
                "start": entity["start"],
                "end": entity["end"],
                "placeholder": entity["placeholder"],
                "score": entity["score"],
            }
            for entity in pii_entities_raw
        ]

        pii_counts = Counter(item["type"] for item in pii_entities_public)
        risk_payload = self._risk_analysis(
            prompt_text=prompt,
            masked_prompt_for_model=masked_prompt_for_model,
            prompt_pii_entities=pii_entities_raw,
            prompt_mask_map=mask_map,
            attachments=attachment_payload,
        )
        combined_mask_map = dict(mask_map)
        combined_mask_map.update(risk_payload.get("attachment_mask_map", {}))
        model_input_text, input_metadata = _compose_model_input(
            masked_prompt=masked_prompt_for_model,
            masked_attachment_chunks=risk_payload.get("masked_attachment_chunks", []),
            attachment_count=len(attachment_payload),
            max_chars=self.max_model_input_chars,
            max_chunks=self.max_attachment_chunks,
        )

        message_id = uuid.uuid4().hex
        record = StoredMessage(
            message_id=message_id,
            conversation_id=resolved_conversation_id,
            session_id=resolved_conversation_id,
            masked_prompt=model_input_text,
            mask_map=combined_mask_map,
            pii_entities=pii_entities_public,
            redaction_summary=redaction_summary,
            risk_score=float(risk_payload["risk_score"]),
            labels=list(risk_payload["labels"]),
            classification=dict(risk_payload["classification"]),
            reasons=list(risk_payload["reasons"]),
            model_input_metadata=input_metadata,
        )
        self.store.put(record)
        self._record_inspection_audit_event(record)

        return {
            "message_id": message_id,
            "conversation_id": resolved_conversation_id,
            "masked_text": model_input_text,
            "pii_found": bool(pii_entities_public),
            "entities": pii_entities_public,
            "entity_counts": dict(pii_counts),
            "risk_score": risk_payload["risk_score"],
            "labels": risk_payload["labels"],
            "classification": risk_payload["classification"],
            "reasons": risk_payload["reasons"],
            "metrics": risk_payload["metrics"],
            "model_input_metadata": input_metadata,
        }

    def chat(
        self,
        *,
        message_id: str,
        unmask_output: bool = False,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> Dict[str, Any]:
        record = self.store.get(message_id)
        if record is None:
            raise KeyError(f"Unknown or expired message_id: {message_id}")

        resolved_model = model or DEFAULT_MODEL
        provider = _model_provider(resolved_model)
        conversation_id = self._record_conversation_id(record)
        runtime_settings = self.current_admin_settings()

        if not runtime_settings["outbound_llm_enabled"]:
            warning = (
                "Request blocked by policy. "
                "Outbound LLM calls are disabled in admin settings."
            )
            LOGGER.warning(
                "Blocked outbound LLM call message_id=%s conversation_id=%s reason=admin_outbound_disabled",
                message_id,
                conversation_id,
            )
            summary = self._persist_turn(
                record=record,
                assistant_content=warning,
                assistant_status="blocked",
                provider="blocked_outbound_policy",
                model=resolved_model,
                usage=None,
            )
            self._record_chat_block_audit_event(
                record=record,
                reason_code="outbound_llm_disabled",
                provider="blocked_outbound_policy",
                model=resolved_model,
                classification_updates={
                    "audit_guardrail_type": "OUTBOUND_LLM_DISABLED",
                },
                reasons=[*record.reasons, "outbound_llm_enabled=false"],
            )
            payload: Dict[str, Any] = {
                "message_id": message_id,
                "conversation_id": summary["id"],
                "masked_response": warning,
                "model": resolved_model,
                "provider": "blocked_outbound_policy",
                "usage": None,
                "warning": warning,
                "blocked": True,
                "guardrail": {
                    "type": "OUTBOUND_LLM_DISABLED",
                },
            }
            if unmask_output:
                payload["final_response"] = warning
            self.store.delete(message_id)
            return payload

        risk_score = float(record.risk_score)
        risk_action = risk_action_for_score(
            int(round(risk_score)),
            runtime_settings["combined_thresholds"],
        )
        combined_block_threshold = float(runtime_settings["combined_thresholds"]["block"])
        if risk_action == "BLOCK" or risk_score >= combined_block_threshold:
            warning = (
                "Request blocked by risk policy: "
                f"risk_score={risk_score:.1f}, action={risk_action or 'UNKNOWN'}, "
                f"threshold={combined_block_threshold:.1f}. "
                "No upstream LLM call was made."
            )
            LOGGER.warning(
                "Blocked outbound LLM call message_id=%s conversation_id=%s risk_score=%.2f action=%s threshold=%.2f",
                message_id,
                conversation_id,
                risk_score,
                risk_action,
                combined_block_threshold,
            )
            summary = self._persist_turn(
                record=record,
                assistant_content=warning,
                assistant_status="blocked",
                provider="blocked_by_risk",
                model=resolved_model,
                usage=None,
            )
            self._record_chat_block_audit_event(
                record=record,
                reason_code="combined_risk_block_enforced",
                provider="blocked_by_risk",
                model=resolved_model,
                classification_updates={
                    "audit_guardrail_type": "RISK_SCORE",
                    "audit_risk_action": risk_action,
                    "audit_guardrail_threshold": combined_block_threshold,
                },
                reasons=[
                    *record.reasons,
                    f"risk_score={risk_score:.1f}",
                    f"risk_action={risk_action}",
                    f"combined_block_threshold={combined_block_threshold:.1f}",
                ],
            )
            payload: Dict[str, Any] = {
                "message_id": message_id,
                "conversation_id": summary["id"],
                "masked_response": warning,
                "model": resolved_model,
                "provider": "blocked_by_risk",
                "usage": None,
                "warning": warning,
                "blocked": True,
                "guardrail": {
                    "type": "RISK_SCORE",
                    "risk_score": risk_score,
                    "risk_action": risk_action,
                    "threshold": combined_block_threshold,
                },
            }
            if unmask_output:
                payload["final_response"] = warning
            self.store.delete(message_id)
            return payload

        prompt_attack_probability = float(record.classification.get("prompt_attack_probability", 0.0))
        prompt_attack_block_threshold = float(runtime_settings["prompt_attack_block_threshold"])
        if prompt_attack_probability >= prompt_attack_block_threshold:
            warning = (
                "Request blocked by prompt-injection guardrail: "
                f"prompt_attack_probability={prompt_attack_probability:.3f} "
                f"meets/exceeds threshold={prompt_attack_block_threshold:.3f}. "
                "No upstream LLM call was made."
            )
            LOGGER.warning(
                "Blocked outbound LLM call message_id=%s conversation_id=%s prompt_attack_probability=%.3f threshold=%.3f",
                message_id,
                conversation_id,
                prompt_attack_probability,
                prompt_attack_block_threshold,
            )
            summary = self._persist_turn(
                record=record,
                assistant_content=warning,
                assistant_status="blocked",
                provider="blocked_by_guardrail",
                model=resolved_model,
                usage=None,
            )
            self._record_chat_block_audit_event(
                record=record,
                reason_code="prompt_attack_block_enforced",
                provider="blocked_by_guardrail",
                model=resolved_model,
                classification_updates={
                    "audit_guardrail_type": "PROMPT_ATTACK_PROBABILITY",
                    "audit_guardrail_threshold": prompt_attack_block_threshold,
                    "audit_prompt_attack_probability": prompt_attack_probability,
                },
                reasons=[
                    *record.reasons,
                    f"prompt_attack_probability={prompt_attack_probability:.3f}",
                    f"prompt_attack_block_threshold={prompt_attack_block_threshold:.3f}",
                ],
            )
            payload: Dict[str, Any] = {
                "message_id": message_id,
                "conversation_id": summary["id"],
                "masked_response": warning,
                "model": resolved_model,
                "provider": "blocked_by_guardrail",
                "usage": None,
                "warning": warning,
                "blocked": True,
                "guardrail": {
                    "type": "PROMPT_ATTACK_PROBABILITY",
                    "prompt_attack_probability": prompt_attack_probability,
                    "threshold": prompt_attack_block_threshold,
                },
            }
            if unmask_output:
                payload["final_response"] = warning
            self.store.delete(message_id)
            return payload

        if provider == "google_ai_studio" and not resolved_model:
            resolved_model = GOOGLE_DEFAULT_MODEL
        history = (
            self.conversation_store.get_langchain_history(conversation_id)
            if conversation_id
            else []
        )
        chat_result = self.chat_runner.invoke(
            provider=provider,
            model=resolved_model,
            system_prompt=MASKED_SYSTEM_PROMPT,
            history=history,
            user_prompt=record.masked_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        masked_response = chat_result.content
        usage = chat_result.usage
        summary = self._persist_turn(
            record=record,
            assistant_content=masked_response,
            assistant_status="completed",
            provider=provider,
            model=resolved_model,
            usage=usage,
        )

        payload: Dict[str, Any] = {
            "message_id": message_id,
            "conversation_id": summary["id"],
            "masked_response": masked_response,
            "model": resolved_model,
            "provider": provider,
            "usage": usage,
        }
        if unmask_output:
            payload["final_response"] = unmask_text(masked_response, record.mask_map)
        self.store.delete(message_id)
        return payload

    def run_masked_llm(
        self,
        *,
        prompt_text: str,
        attachments: List[Dict[str, Any]] | None = None,
        unmask_output: bool = False,
        conversation_id: str | None = None,
        session_id: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> Dict[str, Any]:
        inspected = self.inspect(
            prompt_text=prompt_text,
            attachments=attachments,
            conversation_id=conversation_id,
            session_id=session_id,
        )
        chatted = self.chat(
            message_id=inspected["message_id"],
            unmask_output=unmask_output,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        merged = dict(inspected)
        merged.update(chatted)
        return merged


_DEFAULT_FLOW: MaskedLLMFlow | None = None


def get_default_flow() -> MaskedLLMFlow:
    global _DEFAULT_FLOW
    if _DEFAULT_FLOW is None:
        _DEFAULT_FLOW = MaskedLLMFlow()
    return _DEFAULT_FLOW


def run_masked_llm(
    prompt_text: str,
    attachments: List[Dict[str, Any]] | None = None,
    unmask_output: bool = False,
    conversation_id: str | None = None,
    session_id: str | None = None,
) -> Dict[str, Any]:
    return get_default_flow().run_masked_llm(
        prompt_text=prompt_text,
        attachments=attachments,
        unmask_output=unmask_output,
        conversation_id=conversation_id,
        session_id=session_id,
    )
