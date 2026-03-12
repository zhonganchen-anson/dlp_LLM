"""Rule-based detection for high-severity secrets/tokens."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class SecretHit:
    match_type: str
    source: str
    location: str


SECRET_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("private_key_block", re.compile(r"-----BEGIN (?:[A-Z ]+)?PRIVATE KEY-----")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}\.[A-Za-z0-9._-]{8,}\b"),
    ),
    (
        "generic_api_key_assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|secret)\b\s*[:=]\s*['\"]?[A-Za-z0-9_\-+/=]{16,}['\"]?"
        ),
    ),
    (
        "aws_secret_like_assignment",
        re.compile(
            r"(?i)\baws(.{0,20})?(secret|access).{0,20}[:=]\s*['\"]?[A-Za-z0-9/+=]{20,}['\"]?"
        ),
    ),
]


def detect_secrets(items: Iterable[dict]) -> List[SecretHit]:
    """
    Detect potential secrets from text items.

    Each item is expected to contain keys: text, source, location.
    Secret values are never returned.
    """
    hits: List[SecretHit] = []
    for item in items:
        text = item.get("text", "")
        source = item.get("source", "unknown")
        location = item.get("location", "unknown")
        for match_type, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                hits.append(SecretHit(match_type=match_type, source=source, location=location))
    return hits


def redact_secrets(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Redact secrets from text for safe persistence.

    Returns redacted text plus per-type replacement counts.
    """
    counters = defaultdict(int)
    redacted = text

    for match_type, pattern in SECRET_PATTERNS:
        def _replacement(_: re.Match[str], m_type: str = match_type) -> str:
            counters[m_type] += 1
            return f"<SECRET_{m_type.upper()}_{counters[m_type]}>"

        redacted = pattern.sub(_replacement, redacted)

    return redacted, dict(counters)
