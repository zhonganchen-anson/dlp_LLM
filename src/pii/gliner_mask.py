"""PII detection and masking using local GLiNER, with regex fallback."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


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
    ):
        self.model_name_or_path = model_name_or_path
        self.labels = labels or CANONICAL_LABELS
        self.debug = debug
        self.force_regex_fallback = force_regex_fallback
        self.model = None
        self.backend = "regex_fallback"
        self._load_model()

    def _load_model(self) -> None:
        if self.force_regex_fallback:
            return
        try:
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

        try:
            self.model = GLiNER.from_pretrained(self.model_name_or_path, local_files_only=True)
            self.backend = "gliner"
        except Exception:
            self.model = None
            self.backend = "regex_fallback"

    def _detect_with_gliner(self, text: str) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        query_labels = list(GLINER_QUERY_TO_CANONICAL.keys())
        try:
            raw = self.model.predict_entities(text, labels=query_labels)
        except Exception:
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
        return _regex_fallback_spans(text)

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
