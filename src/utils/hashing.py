"""Small hashing helpers for deterministic IDs."""

from __future__ import annotations

import hashlib


def stable_hash(value: str, length: int = 12) -> str:
    """Return a short deterministic hash for a string."""
    digest = hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()
    return digest[:length]

