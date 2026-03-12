"""In-memory TTL store for message mask maps and masked prompts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional


@dataclass
class StoredMessage:
    message_id: str
    masked_prompt: str
    mask_map: Dict[str, str]
    pii_entities: List[Dict[str, Any]]
    redaction_summary: Dict[str, Any]
    risk_score: float
    labels: List[str]
    classification: Dict[str, Any]
    reasons: List[str]
    session_id: str | None = None
    created_at_epoch: float = field(default_factory=time.time)
    model_input_metadata: Dict[str, Any] = field(default_factory=dict)

    def safe_payload(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("mask_map", None)
        return payload


class SessionStore:
    """Thread-safe in-memory store with TTL and optional masked-only persistence."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        *,
        persist_enabled: bool = False,
        persist_dir: str | Path = "backend/storage/messages",
        persist_masked_only: bool = True,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.persist_enabled = persist_enabled
        self.persist_dir = Path(persist_dir)
        self.persist_masked_only = persist_masked_only
        self._records: Dict[str, StoredMessage] = {}
        self._lock = Lock()

    def _is_expired(self, record: StoredMessage) -> bool:
        return (record.created_at_epoch + self.ttl_seconds) < time.time()

    def purge_expired(self) -> None:
        with self._lock:
            expired = [key for key, record in self._records.items() if self._is_expired(record)]
            for key in expired:
                self._records.pop(key, None)

    def put(self, record: StoredMessage) -> None:
        with self._lock:
            self._records[record.message_id] = record
        if self.persist_enabled:
            self._persist(record)

    def get(self, message_id: str) -> Optional[StoredMessage]:
        self.purge_expired()
        with self._lock:
            return self._records.get(message_id)

    def _persist(self, record: StoredMessage) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        payload = record.safe_payload() if self.persist_masked_only else asdict(record)
        out_path = self.persist_dir / f"{record.message_id}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")

