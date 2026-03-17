"""In-memory TTL store for message mask maps and masked prompts."""

from __future__ import annotations

import json
import sqlite3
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
    conversation_id: str | None = None
    session_id: str | None = None
    created_at_epoch: float = field(default_factory=time.time)
    model_input_metadata: Dict[str, Any] = field(default_factory=dict)

    def safe_payload(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("mask_map", None)
        return payload


class SessionStore:
    """Thread-safe TTL store backed by memory plus SQLite for reload-safe handoff."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        *,
        db_path: str | Path = "data/session_state.db",
        persist_enabled: bool = False,
        persist_dir: str | Path = "backend/storage/messages",
        persist_masked_only: bool = True,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.persist_enabled = persist_enabled
        self.persist_dir = Path(persist_dir)
        self.persist_masked_only = persist_masked_only
        self._records: Dict[str, StoredMessage] = {}
        self._lock = Lock()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pending_messages (
                    message_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at_epoch REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_pending_messages_created
                ON pending_messages (created_at_epoch);
                """
            )

    def _is_expired(self, record: StoredMessage) -> bool:
        return (record.created_at_epoch + self.ttl_seconds) < time.time()

    def purge_expired(self) -> None:
        cutoff_epoch = time.time() - self.ttl_seconds
        with self._lock:
            expired = [key for key, record in self._records.items() if self._is_expired(record)]
            for key in expired:
                self._records.pop(key, None)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM pending_messages WHERE created_at_epoch < ?",
                (cutoff_epoch,),
            )

    def put(self, record: StoredMessage) -> None:
        with self._lock:
            self._records[record.message_id] = record
        self._persist_runtime(record)
        if self.persist_enabled:
            self._persist_debug(record)

    def get(self, message_id: str) -> Optional[StoredMessage]:
        self.purge_expired()
        with self._lock:
            record = self._records.get(message_id)
        if record is not None:
            return record
        record = self._load_runtime(message_id)
        if record is None:
            return None
        with self._lock:
            self._records[message_id] = record
        return record

    def delete(self, message_id: str) -> None:
        with self._lock:
            self._records.pop(message_id, None)
        with self._connect() as conn:
            conn.execute("DELETE FROM pending_messages WHERE message_id = ?", (message_id,))

    def runtime_stats(self) -> Dict[str, Any]:
        self.purge_expired()
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM pending_messages").fetchone()
        return {
            "backend": "memory+sqlite",
            "ttl_seconds": self.ttl_seconds,
            "pending_messages": int(row["total"] if row is not None else 0),
            "db_path": str(self.db_path),
        }

    def _persist_runtime(self, record: StoredMessage) -> None:
        payload = json.dumps(asdict(record), ensure_ascii=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_messages (message_id, payload_json, created_at_epoch)
                VALUES (?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at_epoch = excluded.created_at_epoch
                """,
                (record.message_id, payload, record.created_at_epoch),
            )

    def _load_runtime(self, message_id: str) -> Optional[StoredMessage]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pending_messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(str(row["payload_json"]))
        return StoredMessage(**payload)

    def _persist_debug(self, record: StoredMessage) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        payload = record.safe_payload() if self.persist_masked_only else asdict(record)
        out_path = self.persist_dir / f"{record.message_id}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
