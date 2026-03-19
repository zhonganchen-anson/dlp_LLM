"""Validation helpers for admin-controlled runtime settings."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable, Mapping

from src.pii.gliner_mask import CANONICAL_LABELS


ADMIN_RUNTIME_SETTINGS_KEY = "admin_runtime_settings"
ALLOWED_PII_LABELS = tuple(CANONICAL_LABELS)
DEFAULT_ACTION_THRESHOLDS: Dict[str, int] = {
    "warn": 40,
    "review": 60,
    "block": 80,
}
CHAT_RETENTION_BOUNDS: Dict[str, int] = {
    "min": 1,
    "max": 24 * 365,
    "step": 1,
}
PROBABILITY_THRESHOLD_BOUNDS: Dict[str, float] = {
    "min": 0.0,
    "max": 1.0,
    "step": 0.01,
}
RISK_SCORE_THRESHOLD_BOUNDS: Dict[str, int] = {
    "min": 0,
    "max": 100,
    "step": 1,
}


def normalize_probability_threshold(value: Any, *, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number between 0.0 and 1.0.") from exc
    if parsed < PROBABILITY_THRESHOLD_BOUNDS["min"] or parsed > PROBABILITY_THRESHOLD_BOUNDS["max"]:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0.")
    return round(parsed, 4)


def normalize_risk_thresholds(
    raw: Mapping[str, Any] | None,
    *,
    defaults: Mapping[str, int] | None = None,
    field_name: str,
) -> Dict[str, int]:
    merged = dict(defaults or DEFAULT_ACTION_THRESHOLDS)
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise ValueError(f"{field_name} must be a mapping.")
        merged.update(raw)

    try:
        warn = int(merged["warn"])
        review = int(merged["review"])
        block = int(merged["block"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must define integer warn, review, and block values.") from exc

    bounds = RISK_SCORE_THRESHOLD_BOUNDS
    for label, value in (("warn", warn), ("review", review), ("block", block)):
        if value < bounds["min"] or value > bounds["max"]:
            raise ValueError(f"{field_name}.{label} must be between {bounds['min']} and {bounds['max']}.")
    if not (warn < review < block):
        raise ValueError(f"{field_name} must satisfy warn < review < block.")
    return {
        "warn": warn,
        "review": review,
        "block": block,
    }


def normalize_enabled_pii_labels(
    raw_labels: Iterable[Any] | None,
    *,
    allowed_labels: Iterable[str] = ALLOWED_PII_LABELS,
    defaults: Iterable[str] | None = None,
) -> list[str]:
    allowed = [str(label) for label in allowed_labels]
    if raw_labels is None:
        raw_values = list(defaults or allowed)
    else:
        raw_values = [str(label) for label in raw_labels]

    unknown = [label for label in raw_values if label not in allowed]
    if unknown:
        raise ValueError(f"Unknown PII labels: {', '.join(sorted(set(unknown)))}")

    requested = set(raw_values)
    return [label for label in allowed if label in requested]


def build_admin_settings_defaults(
    *,
    default_enabled_pii_labels: Iterable[str],
    prompt_injection_label_threshold: float,
    prompt_attack_block_threshold: float,
    combined_block_threshold: int,
    outbound_llm_enabled: bool,
) -> Dict[str, Any]:
    normalized_combined_block = max(
        DEFAULT_ACTION_THRESHOLDS["review"] + 1,
        min(RISK_SCORE_THRESHOLD_BOUNDS["max"], int(combined_block_threshold)),
    )
    defaults = {
        "enabled_pii_labels": normalize_enabled_pii_labels(
            default_enabled_pii_labels,
            defaults=ALLOWED_PII_LABELS,
        ),
        "prompt_injection_label_threshold": normalize_probability_threshold(
            prompt_injection_label_threshold,
            field_name="prompt_injection_label_threshold",
        ),
        "prompt_attack_block_threshold": normalize_probability_threshold(
            prompt_attack_block_threshold,
            field_name="prompt_attack_block_threshold",
        ),
        "business_thresholds": dict(DEFAULT_ACTION_THRESHOLDS),
        "combined_thresholds": normalize_risk_thresholds(
            {
                "warn": DEFAULT_ACTION_THRESHOLDS["warn"],
                "review": DEFAULT_ACTION_THRESHOLDS["review"],
                "block": normalized_combined_block,
            },
            field_name="combined_thresholds",
        ),
        "outbound_llm_enabled": bool(outbound_llm_enabled),
    }
    return defaults


def normalize_admin_runtime_settings(
    raw_settings: Mapping[str, Any] | None,
    *,
    defaults: Mapping[str, Any],
    allowed_pii_labels: Iterable[str] = ALLOWED_PII_LABELS,
) -> Dict[str, Any]:
    merged = deepcopy(dict(defaults))
    if raw_settings:
        if not isinstance(raw_settings, Mapping):
            raise ValueError("Admin runtime settings must be a mapping.")
        for key, value in raw_settings.items():
            merged[key] = value

    return {
        "enabled_pii_labels": normalize_enabled_pii_labels(
            merged.get("enabled_pii_labels"),
            allowed_labels=allowed_pii_labels,
            defaults=defaults.get("enabled_pii_labels"),
        ),
        "prompt_injection_label_threshold": normalize_probability_threshold(
            merged.get("prompt_injection_label_threshold"),
            field_name="prompt_injection_label_threshold",
        ),
        "prompt_attack_block_threshold": normalize_probability_threshold(
            merged.get("prompt_attack_block_threshold"),
            field_name="prompt_attack_block_threshold",
        ),
        "business_thresholds": normalize_risk_thresholds(
            merged.get("business_thresholds"),
            defaults=defaults.get("business_thresholds"),
            field_name="business_thresholds",
        ),
        "combined_thresholds": normalize_risk_thresholds(
            merged.get("combined_thresholds"),
            defaults=defaults.get("combined_thresholds"),
            field_name="combined_thresholds",
        ),
        "outbound_llm_enabled": bool(merged.get("outbound_llm_enabled", defaults.get("outbound_llm_enabled", True))),
    }
