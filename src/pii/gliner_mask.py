"""PII detection and masking using local GLiNER, with regex fallback."""

from __future__ import annotations

import importlib
import logging
import os
import platform
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Tuple

from src.utils.tokenizers import ensure_gliner_tokenizer_mistral_regex_fix


LOGGER = logging.getLogger(__name__)


CANONICAL_LABELS = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "ORG",
    "ID",
    "CREDIT_CARD",
    "SSN",
    "DOB",
    "MEDICAL_RECORD",
    "INSURANCE_ID",
    "BANK_ACCOUNT",
    "ROUTING_NUMBER",
    "TAX_ID",
    "PASSPORT",
    "DRIVER_LICENSE",
    "IP_ADDRESS",
    "MAC_ADDRESS",
]
GLINER_QUERY_TO_CANONICAL = {
    "person": "PERSON",
    "email": "EMAIL",
    "phone number": "PHONE",
    "address": "ADDRESS",
    "organization": "ORG",
    "id number": "ID",
    "credit card number": "CREDIT_CARD",
    "social security number": "SSN",
    "date of birth": "DOB",
    "medical record number": "MEDICAL_RECORD",
    "insurance policy number": "INSURANCE_ID",
    "bank account number": "BANK_ACCOUNT",
    "routing number": "ROUTING_NUMBER",
    "tax identification number": "TAX_ID",
    "passport number": "PASSPORT",
    "driver license number": "DRIVER_LICENSE",
    "ip address": "IP_ADDRESS",
    "mac address": "MAC_ADDRESS",
}


def _cuda_available() -> bool:
    try:
        torch = _load_torch_module()
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def _windows_processor_architecture() -> str:
    return (
        os.environ.get("PROCESSOR_ARCHITEW6432")
        or os.environ.get("PROCESSOR_ARCHITECTURE")
        or "AMD64"
    )


@contextmanager
def _fast_windows_platform_probe() -> Iterator[None]:
    if not sys.platform.startswith("win"):
        yield
        return

    architecture = _windows_processor_architecture()
    release = "10"
    version = "10.0.0"
    original_machine = platform.machine
    original_processor = platform.processor
    original_release = platform.release
    original_system = platform.system
    original_uname = platform.uname
    original_version = platform.version

    class _FastUname(tuple):
        __slots__ = ()
        _fields = ("system", "node", "release", "version", "machine", "processor")

        def __new__(cls) -> "_FastUname":
            return tuple.__new__(cls, ("Windows", "", release, version, architecture, architecture))

        @property
        def system(self) -> str:
            return "Windows"

        @property
        def node(self) -> str:
            return ""

        @property
        def release(self) -> str:
            return release

        @property
        def version(self) -> str:
            return version

        @property
        def machine(self) -> str:
            return architecture

        @property
        def processor(self) -> str:
            return architecture

    try:
        platform.machine = lambda: architecture
        platform.processor = lambda: architecture
        platform.release = lambda: release
        platform.system = lambda: "Windows"
        platform.uname = lambda: _FastUname()
        platform.version = lambda: version
        yield
    finally:
        platform.machine = original_machine
        platform.processor = original_processor
        platform.release = original_release
        platform.system = original_system
        platform.uname = original_uname
        platform.version = original_version


def _load_torch_module() -> Any:
    existing = sys.modules.get("torch")
    if existing is not None:
        return existing

    # On some Windows machines the first torch import can stall inside
    # platform WMI queries. Patch those probes just for the import itself.
    with _fast_windows_platform_probe():
        return importlib.import_module("torch")


def _is_retryable_model_runtime_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "mat1 and mat2 must have the same dtype" in message
        or "expected mat1 and mat2 to have the same dtype" in message
        or ("expected scalar type" in message and "but found" in message)
    )


@dataclass
class PiiSpan:
    start: int
    end: int
    label: str
    text: str
    placeholder: str
    score: float | None = None

    def to_audit_dict(self) -> Dict[str, Any]:
        """Safe span payload for disk output (no raw text)."""
        return {
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "placeholder": self.placeholder,
            "score": self.score,
        }


def _normalize_entity(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _resolve_overlaps(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sorted_spans = sorted(
        candidates,
        key=lambda item: (item["start"], -(item["end"] - item["start"]), -(item.get("score", 0.0) or 0.0)),
    )
    selected: List[Dict[str, Any]] = []
    for span in sorted_spans:
        if span["start"] >= span["end"]:
            continue
        if not selected:
            selected.append(span)
            continue
        prev = selected[-1]
        if span["start"] >= prev["end"]:
            selected.append(span)
            continue
        prev_len = prev["end"] - prev["start"]
        span_len = span["end"] - span["start"]
        if span_len > prev_len:
            selected[-1] = span
    return selected


def _regex_fallback_spans(text: str) -> List[Dict[str, Any]]:
    patterns: List[Tuple[str, re.Pattern[str]]] = [
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ("PHONE", re.compile(r"\b(?:\+?1[-.\s]*)?(?:\(?\d{3}\)?[-.\s]*)\d{3}[-.\s]*\d{4}\b")),
        ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
        (
            "DOB",
            re.compile(
                r"(?i)\b(?:dob|date\s+of\s+birth)\s*[:#-]?\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
            ),
        ),
        (
            "MEDICAL_RECORD",
            re.compile(r"(?i)\b(?:mrn|medical\s+record\s+(?:number|no|#)?)\s*[:#-]?\s*[A-Z0-9-]{5,}\b"),
        ),
        (
            "INSURANCE_ID",
            re.compile(
                r"(?i)\b(?:policy|claim|member|subscriber)\s*(?:id|number|no|#)?\s*[:#-]?\s*[A-Z0-9-]{6,}\b"
            ),
        ),
        (
            "BANK_ACCOUNT",
            re.compile(
                r"(?i)\b(?:bank\s+)?account\s*(?:number|no|#)?\s*[:#-]?\s*\d{8,17}\b"
            ),
        ),
        ("ROUTING_NUMBER", re.compile(r"(?i)\brouting\s*(?:number|no|#)?\s*[:#-]?\s*\d{9}\b")),
        (
            "TAX_ID",
            re.compile(
                r"(?i)\b(?:ein|tax\s*(?:id|identifier|identification))\s*[:#-]?\s*(?:\d{2}-\d{7}|[A-Z0-9-]{8,15})\b"
            ),
        ),
        (
            "PASSPORT",
            re.compile(
                r"(?i)\bpassport\s*(?:number|no|#)?\s*[:#-]?\s*[A-Z0-9]{6,12}\b"
            ),
        ),
        (
            "DRIVER_LICENSE",
            re.compile(
                r"(?i)\b(?:driver'?s?\s*license|dl)\s*(?:number|no|#)?\s*[:#-]?\s*[A-Z0-9-]{5,16}\b"
            ),
        ),
        (
            "IP_ADDRESS",
            re.compile(
                r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
            ),
        ),
        (
            "MAC_ADDRESS",
            re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"),
        ),
        ("ID", re.compile(r"\b[A-Z]{1,3}\d{5,12}\b")),
        (
            "ADDRESS",
            re.compile(
                r"\b\d{1,6}\s+[A-Za-z0-9.\s]+(?:Street|St|Road|Rd|Avenue|Ave|Boulevard|Blvd|Lane|Ln)\b",
                flags=re.IGNORECASE,
            ),
        ),
        (
            "ORG",
            re.compile(
                r"\b[A-Z][A-Za-z0-9&\-\s]{1,60}\s(?:Inc|LLC|Ltd|Corporation|Corp|Company|Co)\b",
                flags=re.IGNORECASE,
            ),
        ),
    ]
    spans: List[Dict[str, Any]] = []
    for label, pattern in patterns:
        for match in pattern.finditer(text):
            spans.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "label": label,
                    "text": match.group(0),
                    "score": None,
                }
            )
    return _resolve_overlaps(spans)


class GlinerPIIMasker:
    """Wrapper for local GLiNER PII detection and stable placeholder masking."""

    def __init__(
        self,
        model_name_or_path: str,
        labels: List[str] | None = None,
        debug: bool = False,
        force_regex_fallback: bool = False,
        force_cuda: bool = False,
    ):
        self.model_name_or_path = model_name_or_path
        self.labels = labels or CANONICAL_LABELS
        self.debug = debug
        self.force_regex_fallback = force_regex_fallback
        self.force_cuda = force_cuda
        self.model = None
        self.backend = "regex_fallback"
        self.device = "cpu"
        self._load_model()

    def runtime_info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "device": self.device,
            "force_cuda": self.force_cuda,
            "enabled_labels": list(self.labels),
        }

    def set_labels(self, labels: List[str]) -> None:
        self.labels = list(labels or CANONICAL_LABELS)

    def _build_gliner_model(self, target_device: str):
        from gliner import GLiNER  # type: ignore

        ensure_gliner_tokenizer_mistral_regex_fix()
        model = GLiNER.from_pretrained(self.model_name_or_path, local_files_only=True)
        if hasattr(model, "to"):
            try:
                torch = _load_torch_module()
                model = model.to(dtype=torch.float32)
            except Exception:
                pass
            if target_device == "cuda":
                model = model.to("cuda")
        return model

    def _reload_model_on_cpu(self) -> None:
        self.model = self._build_gliner_model("cpu")
        self.backend = "gliner"
        self.device = "cpu"

    def _load_model(self) -> None:
        if self.force_regex_fallback:
            return
        try:
            with _fast_windows_platform_probe():
                _load_torch_module()
                from gliner import GLiNER  # type: ignore
        except Exception:
            return

        model_path = Path(self.model_name_or_path)
        if not model_path.exists():
            LOGGER.warning(
                "GLiNER local model path not found: %s. Falling back to regex backend.",
                self.model_name_or_path,
            )
            return

        target_device = "cuda" if _cuda_available() else "cpu"
        if self.force_cuda and target_device != "cuda":
            raise RuntimeError("DLP_FORCE_CUDA=true but CUDA is unavailable for GLiNER.")

        try:
            self.model = self._build_gliner_model(target_device)
            self.backend = "gliner"
            self.device = target_device
        except Exception as exc:
            if target_device == "cuda" and not self.force_cuda:
                LOGGER.warning(
                    "Failed to load GLiNER on cuda (%s). Retrying on CPU.",
                    exc,
                )
                try:
                    self._reload_model_on_cpu()
                    return
                except Exception as cpu_exc:
                    exc = cpu_exc
                    target_device = "cpu"
            if self.force_cuda:
                raise RuntimeError(f"Failed to load GLiNER on CUDA: {exc}") from exc
            LOGGER.warning(
                "Failed to load GLiNER on %s (%s). Falling back to regex backend.",
                target_device,
                exc,
            )
            self.model = None
            self.backend = "regex_fallback"
            self.device = "cpu"

    def _detect_with_gliner(self, text: str) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        query_labels = list(GLINER_QUERY_TO_CANONICAL.keys())
        try:
            raw = self.model.predict_entities(text, labels=query_labels)
        except Exception as exc:
            if self.device == "cuda" and _is_retryable_model_runtime_error(exc) and not self.force_cuda:
                LOGGER.warning(
                    "Retrying GLiNER inference on CPU after CUDA runtime failure: %s",
                    exc,
                )
                try:
                    self._reload_model_on_cpu()
                    assert self.model is not None
                    raw = self.model.predict_entities(text, labels=query_labels)
                except Exception as retry_exc:
                    LOGGER.warning(
                        "Failed to recover GLiNER on CPU after CUDA runtime failure (%s). Falling back to regex.",
                        retry_exc,
                    )
                    return []
            else:
                if self.force_cuda and self.device == "cuda":
                    raise RuntimeError(f"GLiNER CUDA inference failed: {exc}") from exc
                LOGGER.warning("GLiNER inference failed on %s (%s). Falling back to regex.", self.device, exc)
                return []

        spans: List[Dict[str, Any]] = []
        for item in raw:
            raw_label = str(item.get("label", "")).strip().lower()
            canonical = GLINER_QUERY_TO_CANONICAL.get(raw_label)
            if not canonical or canonical not in self.labels:
                continue
            spans.append(
                {
                    "start": int(item.get("start", 0)),
                    "end": int(item.get("end", 0)),
                    "label": canonical,
                    "text": str(item.get("text", "")),
                    "score": float(item.get("score", 0.0)),
                }
            )
        return _resolve_overlaps(spans)

    def detect_entities(self, text: str) -> List[Dict[str, Any]]:
        if self.backend == "gliner":
            spans = self._detect_with_gliner(text)
            if spans:
                return spans
        allowed = set(self.labels)
        return [span for span in _regex_fallback_spans(text) if span["label"] in allowed]

    def mask_text(self, text: str) -> Dict[str, Any]:
        spans_raw = self.detect_entities(text)
        entity_to_placeholder: Dict[Tuple[str, str], str] = {}
        counters: Dict[str, int] = defaultdict(int)
        spans: List[PiiSpan] = []

        for span in spans_raw:
            label = span["label"]
            raw_entity = span["text"]
            key = (label, _normalize_entity(raw_entity))
            if key in entity_to_placeholder:
                placeholder = entity_to_placeholder[key]
            else:
                counters[label] += 1
                placeholder = f"<{label}_{counters[label]}>"
                entity_to_placeholder[key] = placeholder

            spans.append(
                PiiSpan(
                    start=span["start"],
                    end=span["end"],
                    label=label,
                    text=raw_entity,
                    placeholder=placeholder,
                    score=span.get("score"),
                )
            )

        masked = text
        for span in sorted(spans, key=lambda s: s.start, reverse=True):
            masked = masked[: span.start] + span.placeholder + masked[span.end :]

        return {
            "masked_text": masked,
            "pii_spans": spans,
            "entity_map": entity_to_placeholder,
            "backend": self.backend,
        }

    def mask_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.mask_text(text) for text in texts]
