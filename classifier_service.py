"""Local-only DLP inference service.

This module loads all models once and runs:
PII detection -> masking -> prompt injection detection -> business sensitivity
classification -> risk scoring -> allow/block decision.
"""

from __future__ import annotations

import re
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
from gliner import GLiNER
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Pipeline,
    pipeline,
)

from src.utils.tokenizers import (
    ensure_gliner_tokenizer_mistral_regex_fix,
    load_tokenizer_with_mistral_regex_fix,
)


DEFAULT_GLINER_PATH = "./models/gliner_pii"
DEFAULT_PROMPT_INJECTION_PATH = "./models/prompt_injection_model"
DEFAULT_ZERO_SHOT_PATH = "./models/deberta_zeroshot"

DEFAULT_PII_LABELS: tuple[str, ...] = (
    "person",
    "email",
    "phone number",
    "address",
    "ssn",
    "credit card",
    "passport number",
)

DEFAULT_BUSINESS_LABELS: tuple[str, ...] = (
    "business confidential information",
    "legal contract",
    "financial report",
    "internal corporate communication",
    "public information",
)

PUBLIC_INFORMATION_LABEL = "public information"
MAX_SEQUENCE_LENGTH = 512


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_label(label: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", (label or "").strip().upper())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "ENTITY"


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _to_list_output(outputs: Any) -> List[Dict[str, Any]]:
    """Normalize text-classification output to list[dict]."""
    if isinstance(outputs, dict):
        return [outputs]
    if isinstance(outputs, list):
        if outputs and isinstance(outputs[0], dict):
            return outputs
        if outputs and isinstance(outputs[0], list):
            # Single-item batch with return_all_scores/top_k=None.
            return list(outputs[0])
    return []


def _resolve_overlaps(entities: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep non-overlapping entities, preferring higher-score/longer spans."""
    ordered = sorted(
        entities,
        key=lambda item: (
            int(item.get("start", 0)),
            -(int(item.get("end", 0)) - int(item.get("start", 0))),
            -(float(item.get("score", 0.0) or 0.0)),
        ),
    )
    selected: List[Dict[str, Any]] = []
    for entity in ordered:
        start = int(entity.get("start", 0))
        end = int(entity.get("end", 0))
        if end <= start:
            continue
        if not selected:
            selected.append(entity)
            continue
        prev = selected[-1]
        prev_start = int(prev.get("start", 0))
        prev_end = int(prev.get("end", 0))
        if start >= prev_end:
            selected.append(entity)
            continue
        prev_len = prev_end - prev_start
        curr_len = end - start
        prev_score = float(prev.get("score", 0.0) or 0.0)
        curr_score = float(entity.get("score", 0.0) or 0.0)
        if curr_score > prev_score or (curr_score == prev_score and curr_len > prev_len):
            selected[-1] = entity
    return selected


@dataclass
class ServiceConfig:
    gliner_model_path: str = DEFAULT_GLINER_PATH
    prompt_injection_model_path: str = DEFAULT_PROMPT_INJECTION_PATH
    zero_shot_model_path: str = DEFAULT_ZERO_SHOT_PATH
    pii_labels: Sequence[str] = DEFAULT_PII_LABELS
    business_labels: Sequence[str] = DEFAULT_BUSINESS_LABELS
    public_label: str = PUBLIC_INFORMATION_LABEL
    max_sequence_length: int = MAX_SEQUENCE_LENGTH
    enforce_offline: bool = True


class DLPClassifierService:
    """DLP inference pipeline with one-time local model loading."""

    def __init__(self, config: ServiceConfig | None = None):
        self.config = config or ServiceConfig()
        if self.config.enforce_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.device = 0 if torch.cuda.is_available() else -1
        self.device_name = "cuda" if self.device >= 0 else "cpu"

        self._gliner_model = self._load_gliner(self.config.gliner_model_path)
        self._prompt_detector = self._load_text_classifier(self.config.prompt_injection_model_path)
        self._zero_shot_classifier = self._load_zero_shot(self.config.zero_shot_model_path)

    @staticmethod
    def _require_local_dir(path: str) -> str:
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Local model directory not found: {resolved}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Model path is not a directory: {resolved}")
        return str(resolved)

    def _load_gliner(self, model_path: str) -> GLiNER:
        local_path = self._require_local_dir(model_path)
        ensure_gliner_tokenizer_mistral_regex_fix()
        try:
            return GLiNER.from_pretrained(local_path, local_files_only=True)
        except TypeError:
            # Some GLiNER versions do not expose local_files_only.
            return GLiNER.from_pretrained(local_path)

    def _load_text_classifier(self, model_path: str) -> Pipeline:
        local_path = self._require_local_dir(model_path)
        tokenizer = load_tokenizer_with_mistral_regex_fix(
            local_path,
            auto_tokenizer_cls=AutoTokenizer,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            local_path,
            local_files_only=True,
        )
        return pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=self.device,
        )

    def _load_zero_shot(self, model_path: str) -> Pipeline:
        local_path = self._require_local_dir(model_path)
        tokenizer = load_tokenizer_with_mistral_regex_fix(
            local_path,
            auto_tokenizer_cls=AutoTokenizer,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            local_path,
            local_files_only=True,
        )
        return pipeline(
            "zero-shot-classification",
            model=model,
            tokenizer=tokenizer,
            device=self.device,
        )

    def detect_pii(self, text: str) -> List[Dict[str, Any]]:
        """Detect PII entities with GLiNER."""
        if not text:
            return []
        raw_entities = self._gliner_model.predict_entities(
            text,
            labels=list(self.config.pii_labels),
        )
        normalized: List[Dict[str, Any]] = []
        for item in raw_entities:
            normalized.append(
                {
                    "text": str(item.get("text", "")),
                    "label": str(item.get("label", "")),
                    "start": int(item.get("start", 0)),
                    "end": int(item.get("end", 0)),
                    "score": float(item.get("score", 0.0)),
                }
            )
        return _resolve_overlaps(normalized)

    def mask_pii(
        self,
        text: str,
        entities: Sequence[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, str], List[Dict[str, Any]]]:
        """Mask detected entities and return masked text + placeholder map."""
        if not text or not entities:
            return text, {}, []

        counters: Dict[str, int] = {}
        key_to_placeholder: Dict[Tuple[str, str], str] = {}
        placeholder_map: Dict[str, str] = {}
        entities_with_placeholders: List[Dict[str, Any]] = []

        for entity in sorted(entities, key=lambda e: int(e.get("start", 0))):
            label = _normalize_label(str(entity.get("label", "")))
            value = str(entity.get("text", ""))
            key = (label, _normalize_text(value))
            placeholder = key_to_placeholder.get(key)
            if placeholder is None:
                counters[label] = counters.get(label, 0) + 1
                placeholder = f"<{label}_{counters[label]}>"
                key_to_placeholder[key] = placeholder
                placeholder_map[placeholder] = value

            enriched = dict(entity)
            enriched["placeholder"] = placeholder
            entities_with_placeholders.append(enriched)

        masked_text = text
        for entity in sorted(entities_with_placeholders, key=lambda e: int(e["start"]), reverse=True):
            start = int(entity["start"])
            end = int(entity["end"])
            placeholder = str(entity["placeholder"])
            masked_text = masked_text[:start] + placeholder + masked_text[end:]

        return masked_text, placeholder_map, entities_with_placeholders

    def detect_prompt_attack(self, text: str) -> float:
        """Return prompt-injection attack probability in [0,1]."""
        if not text:
            return 0.0
        raw = self._prompt_detector(
            text,
            truncation=True,
            max_length=self.config.max_sequence_length,
            top_k=None,
        )
        scores = _to_list_output(raw)
        return self._extract_attack_probability(scores)

    @staticmethod
    def _extract_attack_probability(scores: Sequence[Dict[str, Any]]) -> float:
        if not scores:
            return 0.0

        attack_keywords = ("attack", "inject", "injection", "malicious", "jailbreak", "unsafe")
        safe_keywords = ("safe", "benign", "clean", "normal", "allow")

        attack_candidates: List[float] = []
        safe_candidates: List[float] = []
        label1_candidates: List[float] = []

        for item in scores:
            label = str(item.get("label", "")).strip().lower()
            score = _clamp01(float(item.get("score", 0.0)))
            if any(keyword in label for keyword in attack_keywords):
                attack_candidates.append(score)
            if any(keyword in label for keyword in safe_keywords):
                safe_candidates.append(score)
            if re.fullmatch(r"label[_\s-]*1", label):
                label1_candidates.append(score)

        if attack_candidates:
            return _clamp01(max(attack_candidates))
        if label1_candidates:
            return _clamp01(max(label1_candidates))
        if safe_candidates:
            return _clamp01(1.0 - max(safe_candidates))

        # Conservative fallback for unknown label schemes.
        return _clamp01(max(_clamp01(float(item.get("score", 0.0))) for item in scores))

    def classify_business_sensitivity(self, text: str) -> Tuple[str, float]:
        """Return (business_label, business_score) from zero-shot classification."""
        if not text:
            return self.config.public_label, 0.0

        out = self._zero_shot_classifier(
            text,
            candidate_labels=list(self.config.business_labels),
            multi_label=True,
            truncation=True,
            max_length=self.config.max_sequence_length,
            hypothesis_template="This text is {}.",
        )
        labels = list(out.get("labels", []))
        scores = [float(score) for score in out.get("scores", [])]
        paired = list(zip(labels, scores))
        if not paired:
            return self.config.public_label, 0.0

        sensitive_pairs = [(label, score) for label, score in paired if label != self.config.public_label]
        if sensitive_pairs:
            best_label, best_score = max(sensitive_pairs, key=lambda item: item[1])
            return str(best_label), _clamp01(best_score)

        best_label, best_score = max(paired, key=lambda item: item[1])
        return str(best_label), _clamp01(best_score)

    def _compute_pii_score(self, entities: Sequence[Dict[str, Any]]) -> float:
        if not entities:
            return 0.0
        scores = [entity.get("score") for entity in entities if entity.get("score") is not None]
        if scores:
            no_pii_prob = 1.0
            for score in scores:
                no_pii_prob *= (1.0 - _clamp01(float(score)))
            return _clamp01(1.0 - no_pii_prob)
        return _clamp01(min(1.0, len(entities) / 5.0))

    @staticmethod
    def compute_risk_score(pii_score: float, injection_score: float, business_score: float) -> float:
        return _clamp01(0.4 * _clamp01(pii_score) + 0.3 * _clamp01(injection_score) + 0.3 * _clamp01(business_score))

    @staticmethod
    def should_block(risk_score: float) -> bool:
        return float(risk_score) > 0.6

    def process(self, text: str) -> Dict[str, Any]:
        entities = self.detect_pii(text)
        masked_text, _, pii_entities = self.mask_pii(text, entities)
        pii_score = self._compute_pii_score(pii_entities)
        prompt_attack_score = self.detect_prompt_attack(masked_text)
        business_label, business_score = self.classify_business_sensitivity(masked_text)
        risk_score = self.compute_risk_score(
            pii_score=pii_score,
            injection_score=prompt_attack_score,
            business_score=business_score,
        )
        block_llm = self.should_block(risk_score)

        return {
            "masked_text": masked_text,
            "pii_entities": pii_entities,
            "prompt_attack_score": prompt_attack_score,
            "business_label": business_label,
            "business_score": business_score,
            "risk_score": risk_score,
            "block_llm": block_llm,
        }

    def process_batch(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        if not texts:
            return []

        base_records: List[Dict[str, Any]] = []
        masked_texts: List[str] = []
        for text in texts:
            entities = self.detect_pii(text)
            masked_text, _, pii_entities = self.mask_pii(text, entities)
            pii_score = self._compute_pii_score(pii_entities)
            base_records.append(
                {
                    "masked_text": masked_text,
                    "pii_entities": pii_entities,
                    "pii_score": pii_score,
                }
            )
            masked_texts.append(masked_text)

        injection_scores = self._batch_detect_prompt_attack(masked_texts)
        business_results = self._batch_classify_business(masked_texts)

        results: List[Dict[str, Any]] = []
        for record, injection_score, (business_label, business_score) in zip(
            base_records, injection_scores, business_results
        ):
            risk_score = self.compute_risk_score(
                pii_score=float(record["pii_score"]),
                injection_score=float(injection_score),
                business_score=float(business_score),
            )
            results.append(
                {
                    "masked_text": record["masked_text"],
                    "pii_entities": record["pii_entities"],
                    "prompt_attack_score": float(injection_score),
                    "business_label": business_label,
                    "business_score": float(business_score),
                    "risk_score": risk_score,
                    "block_llm": self.should_block(risk_score),
                }
            )

        return results

    def _batch_detect_prompt_attack(self, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        try:
            raw = self._prompt_detector(
                list(texts),
                truncation=True,
                max_length=self.config.max_sequence_length,
                top_k=None,
            )
            outputs: List[List[Dict[str, Any]]]
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                outputs = raw
            elif isinstance(raw, list) and raw and isinstance(raw[0], dict):
                outputs = [raw]
            else:
                outputs = [[] for _ in texts]
            if len(outputs) == len(texts):
                return [self._extract_attack_probability(item) for item in outputs]
            return [self.detect_prompt_attack(text) for text in texts]
        except Exception:
            # Fallback to per-item inference if batch shape differs by transformers version.
            return [self.detect_prompt_attack(text) for text in texts]

    def _batch_classify_business(self, texts: Sequence[str]) -> List[Tuple[str, float]]:
        if not texts:
            return []
        try:
            raw = self._zero_shot_classifier(
                list(texts),
                candidate_labels=list(self.config.business_labels),
                multi_label=True,
                truncation=True,
                max_length=self.config.max_sequence_length,
                hypothesis_template="This text is {}.",
            )
            if isinstance(raw, dict):
                raw_list = [raw]
            elif isinstance(raw, list):
                raw_list = raw
            else:
                raw_list = []

            results: List[Tuple[str, float]] = []
            for item in raw_list:
                labels = list(item.get("labels", []))
                scores = [float(score) for score in item.get("scores", [])]
                paired = list(zip(labels, scores))
                sensitive_pairs = [
                    (label, score)
                    for label, score in paired
                    if label != self.config.public_label
                ]
                if sensitive_pairs:
                    label, score = max(sensitive_pairs, key=lambda pair: pair[1])
                elif paired:
                    label, score = max(paired, key=lambda pair: pair[1])
                else:
                    label, score = self.config.public_label, 0.0
                results.append((str(label), _clamp01(score)))
            if len(results) == len(texts):
                return results
            return [self.classify_business_sensitivity(text) for text in texts]
        except Exception:
            return [self.classify_business_sensitivity(text) for text in texts]


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_SERVICE: DLPClassifierService | None = None


def get_default_service() -> DLPClassifierService:
    """Return a singleton service to avoid repeated model loading."""
    global _DEFAULT_SERVICE
    with _DEFAULT_LOCK:
        if _DEFAULT_SERVICE is None:
            _DEFAULT_SERVICE = DLPClassifierService()
        return _DEFAULT_SERVICE


def detect_pii(text: str) -> List[Dict[str, Any]]:
    return get_default_service().detect_pii(text)


def detect_prompt_attack(text: str) -> float:
    return get_default_service().detect_prompt_attack(text)


def classify_business_sensitivity(text: str) -> Tuple[str, float]:
    return get_default_service().classify_business_sensitivity(text)
