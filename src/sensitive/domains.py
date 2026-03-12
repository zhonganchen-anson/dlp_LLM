"""Domain scenario detection for regulated and enterprise workflows."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class DomainHit:
    domain: str
    indicator: str
    source: str
    location: str
    snippet: str


DOMAIN_PROFILES: Dict[str, List[str]] = {
    "healthcare": [
        "patient",
        "clinical note",
        "diagnosis",
        "treatment plan",
        "medical record",
        "mrn",
        "phi",
        "ehr",
        "icd",
    ],
    "finance": [
        "account number",
        "routing number",
        "transaction",
        "wire transfer",
        "credit card",
        "loan",
        "claim number",
        "policy number",
        "ssn",
    ],
    "legal": [
        "attorney-client",
        "privileged",
        "work product",
        "discovery",
        "deposition",
        "litigation",
        "contract",
        "nda",
        "legal hold",
    ],
    "enterprise_governance": [
        "data governance",
        "data inventory",
        "data catalog",
        "records management",
        "retention schedule",
        "classification policy",
        "internal use only",
        "confidential",
    ],
    "privacy_compliance": [
        "gdpr",
        "hipaa",
        "ccpa",
        "cpra",
        "privacy impact assessment",
        "consent",
        "data subject request",
        "right to be forgotten",
        "pii",
    ],
    "cybersecurity": [
        "incident response",
        "security report",
        "security log",
        "breach",
        "ioc",
        "vulnerability",
        "cve",
        "siem",
        "token",
        "api key",
    ],
    "content_moderation": [
        "user-generated content",
        "moderation queue",
        "profile",
        "comment",
        "post",
        "doxx",
        "contact info",
        "phone number",
        "email address",
    ],
}


def _snippet(text: str, start: int, end: int, window: int = 60) -> str:
    left = max(0, start - window)
    right = min(len(text), end + window)
    return text[left:right].replace("\n", " ").strip()


def _compile_indicator_pattern(indicator: str) -> re.Pattern[str]:
    escaped = re.escape(indicator).replace(r"\ ", r"\s+")
    return re.compile(rf"\b{escaped}\b", flags=re.IGNORECASE)


_COMPILED_DOMAIN_PATTERNS: Dict[str, List[Tuple[str, re.Pattern[str]]]] = {
    domain: [(indicator, _compile_indicator_pattern(indicator)) for indicator in indicators]
    for domain, indicators in DOMAIN_PROFILES.items()
}


def detect_domain_hits(chunks: Iterable[Dict[str, str]]) -> List[DomainHit]:
    """
    Detect domain scenario signals from masked-safe text chunks.

    Each chunk should include text, source, and location keys.
    """
    hits: List[DomainHit] = []
    for chunk in chunks:
        text = chunk.get("text", "")
        source = chunk.get("source", "unknown")
        location = chunk.get("location", "unknown")

        for domain, pattern_items in _COMPILED_DOMAIN_PATTERNS.items():
            for indicator, pattern in pattern_items:
                for match in pattern.finditer(text):
                    hits.append(
                        DomainHit(
                            domain=domain,
                            indicator=indicator,
                            source=source,
                            location=location,
                            snippet=_snippet(text, match.start(), match.end()),
                        )
                    )
    return hits


def summarize_domain_hits(hits: Iterable[DomainHit]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for hit in hits:
        counts[hit.domain] += 1
    return dict(counts)
