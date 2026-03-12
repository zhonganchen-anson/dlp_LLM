"""Policy loading utilities for configurable thresholds and limits."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_POLICY: Dict[str, Any] = {
    "random_seed": 42,
    "pii": {
        "gliner_model": "models/gliner",
        "labels": [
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
        ],
    },
    "extraction": {
        "max_chars_per_file": 200_000,
        "max_chunk_chars": 1_500,
        "max_cells_per_sheet": 4_000,
        "max_file_seconds": 20,
        "max_zip_files": 200,
        "max_zip_depth": 3,
        "max_zip_total_uncompressed_mb": 40,
        "max_zip_single_file_mb": 8,
    },
    "sensitive": {
        "delib_threshold": 0.85,
        "domain_min_hits": 1,
        "strong_keywords": [
            "pricing",
            "margin",
            "contract",
            "nda",
            "roadmap",
            "incident",
            "customer list",
        ],
    },
    "secrets": {
        "enable": True,
    },
    "risk": {
        "weights": {
            "pii_total": 0.8,
            "pii_types": 3.0,
            "secrets": 30.0,
            "delib": 30.0,
            "keywords": 4.0,
            "domain_hits": 2.0,
            "domain_types": 4.0,
            "extraction_failures": 2.5,
            "business_sensitive_bonus": 12.0,
        },
        "warn_threshold": 35.0,
        "block_threshold": 70.0,
        "minimum_block_score_with_secret": 85.0,
        "block_on_any_secret": True,
        "severity_thresholds": {
            "PUBLIC": 0.0,
            "INTERNAL": 25.0,
            "CONFIDENTIAL": 50.0,
            "RESTRICTED": 75.0,
        },
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_policy(path: str | Path | None) -> Dict[str, Any]:
    """Load YAML policy and merge with built-in defaults."""
    if not path:
        return deepcopy(DEFAULT_POLICY)

    policy_path = Path(path)
    if not policy_path.exists():
        return deepcopy(DEFAULT_POLICY)

    with policy_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Policy file must be a mapping: {policy_path}")

    return _deep_merge(DEFAULT_POLICY, raw)
