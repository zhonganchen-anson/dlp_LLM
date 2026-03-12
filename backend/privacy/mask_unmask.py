"""Mask and unmask helpers built on top of existing GLiNER masking."""

from __future__ import annotations

from collections import Counter
from threading import Lock
from typing import Any, Dict, List, Sequence, Tuple

from src.pii.gliner_mask import CANONICAL_LABELS, GlinerPIIMasker


_MASKER_LOCK = Lock()
_MASKER_CACHE: Dict[Tuple[str, Tuple[str, ...]], GlinerPIIMasker] = {}


def _get_masker(model_name_or_path: str, labels: Sequence[str]) -> GlinerPIIMasker:
    key = (model_name_or_path, tuple(labels))
    with _MASKER_LOCK:
        if key not in _MASKER_CACHE:
            _MASKER_CACHE[key] = GlinerPIIMasker(
                model_name_or_path=model_name_or_path,
                labels=list(labels),
                debug=False,
            )
        return _MASKER_CACHE[key]


def apply_mask(
    text: str,
    attachments: List[Any] | None = None,
    *,
    model_name_or_path: str = "models/gliner",
    labels: Sequence[str] | None = None,
    masker: GlinerPIIMasker | None = None,
) -> Tuple[str, Dict[str, str], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Mask PII in `text` and return deterministic placeholders plus map.

    `mask_map` format is `{placeholder: original_value}`.
    """
    active_labels = list(labels or CANONICAL_LABELS)
    active_masker = masker or _get_masker(model_name_or_path, active_labels)
    result = active_masker.mask_text(text or "")
    pii_spans = result["pii_spans"]

    mask_map: Dict[str, str] = {}
    pii_entities: List[Dict[str, Any]] = []
    type_counter: Counter[str] = Counter()

    for span in pii_spans:
        placeholder = span.placeholder
        if placeholder not in mask_map:
            mask_map[placeholder] = span.text
        type_counter[span.label] += 1
        pii_entities.append(
            {
                "type": span.label,
                "start": span.start,
                "end": span.end,
                "placeholder": placeholder,
                "score": span.score,
                "text": span.text,
            }
        )

    redaction_summary = {
        "pii_total": len(pii_entities),
        "pii_types": dict(type_counter),
        "attachment_count": len(attachments or []),
        "backend": result.get("backend", "unknown"),
    }

    return result["masked_text"], mask_map, pii_entities, redaction_summary


def unmask_text(text: str, mask_map: Dict[str, str]) -> str:
    """Replace placeholders with original values, guarding overlapping placeholders."""
    restored = text or ""
    for placeholder in sorted(mask_map.keys(), key=len, reverse=True):
        restored = restored.replace(placeholder, mask_map[placeholder])
    return restored
