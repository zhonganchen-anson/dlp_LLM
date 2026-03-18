"""SQLite-backed storage for persistent masked chat conversations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_CHAT_RETENTION_HOURS = 24
MAX_CHAT_RETENTION_HOURS = 24 * 365


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_cutoff(hours: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")


def _serialize_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def _deserialize_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _collapse_whitespace(value: str) -> str:
    return " ".join((value or "").strip().split())


def _trim_text(value: str, limit: int) -> str:
    collapsed = _collapse_whitespace(value)
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: max(0, limit - 3)].rstrip()}..."


def _title_from_masked_content(masked_content: str, fallback: str = "New chat") -> str:
    lines = [line.strip() for line in (masked_content or "").splitlines() if line.strip()]
    if not lines:
        return fallback
    candidate = lines[0]
    if candidate.upper() == "[PROMPT]" and len(lines) > 1:
        candidate = lines[1]
    return _trim_text(candidate, 60) or fallback


def _preview_from_content(masked_content: str) -> str:
    return _trim_text(masked_content, 90)


def _normalize_retention_hours(value: Any) -> int:
    try:
        hours = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Chat history retention must be an integer number of hours.") from exc
    if hours < 1 or hours > MAX_CHAT_RETENTION_HOURS:
        raise ValueError(
            f"Chat history retention must be between 1 and {MAX_CHAT_RETENTION_HOURS} hours."
        )
    return hours


class ConversationStore:
    """Stores masked-only conversation transcripts in SQLite."""

    def __init__(self, db_path: str | Path = "data/chat_history.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()
        self._seed_defaults()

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
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content_masked TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk_score REAL,
                    labels_json TEXT,
                    classification_json TEXT,
                    reasons_json TEXT,
                    provider TEXT,
                    model TEXT,
                    usage_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                ON messages (conversation_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations (updated_at DESC, created_at DESC);
                """
            )

    def _seed_defaults(self) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                """,
                ("chat_retention_hours", _serialize_json(DEFAULT_CHAT_RETENTION_HOURS), now),
            )

    def get_json_setting(self, key: str, default: Any = None) -> tuple[Any, str | None]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT value_json, updated_at
                FROM app_settings
                WHERE key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return deepcopy(default), None
        return _deserialize_json(row["value_json"], deepcopy(default)), row["updated_at"]

    def set_json_setting(self, key: str, value: Any) -> str:
        updated_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, _serialize_json(value), updated_at),
            )
        return updated_at

    def ensure_json_setting(self, key: str, default: Any) -> tuple[Any, str]:
        value, updated_at = self.get_json_setting(key, default)
        if updated_at is not None:
            return value, updated_at
        updated_at = self.set_json_setting(key, default)
        return deepcopy(default), updated_at

    def get_chat_retention_hours(self) -> int:
        raw_value, _ = self.get_json_setting("chat_retention_hours", DEFAULT_CHAT_RETENTION_HOURS)
        return _normalize_retention_hours(raw_value)

    def get_settings(self) -> Dict[str, Any]:
        chat_retention_hours = self.get_chat_retention_hours()
        return {
            "chat_retention_hours": chat_retention_hours,
            "default_chat_retention_hours": DEFAULT_CHAT_RETENTION_HOURS,
        }

    def set_chat_retention_hours(self, hours: int) -> Dict[str, Any]:
        chat_retention_hours = _normalize_retention_hours(hours)
        self.set_json_setting("chat_retention_hours", chat_retention_hours)
        return self.get_settings()

    def purge_expired_conversations(self) -> Dict[str, Any]:
        chat_retention_hours = self.get_chat_retention_hours()
        cutoff = _utc_cutoff(chat_retention_hours)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id
                FROM conversations
                WHERE updated_at < ?
                ORDER BY updated_at ASC, created_at ASC
                """,
                (cutoff,),
            ).fetchall()
            deleted_conversation_ids = [str(row["id"]) for row in rows]
            if deleted_conversation_ids:
                placeholders = ", ".join("?" for _ in deleted_conversation_ids)
                conn.execute(
                    f"DELETE FROM messages WHERE conversation_id IN ({placeholders})",
                    deleted_conversation_ids,
                )
                conn.execute(
                    f"DELETE FROM conversations WHERE id IN ({placeholders})",
                    deleted_conversation_ids,
                )
        return {
            "deleted_conversation_ids": deleted_conversation_ids,
            "deleted_count": len(deleted_conversation_ids),
            "chat_retention_hours": chat_retention_hours,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                """
                DELETE FROM messages
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )
            conn.execute(
                """
                DELETE FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            )
        return True

    def create_conversation(self, conversation_id: str | None = None, title: str = "New chat") -> Dict[str, Any]:
        now = _utc_now()
        created_id = conversation_id or uuid.uuid4().hex
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (created_id, title, now, now),
            )
        return {
            "id": created_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "last_message_preview": "",
        }

    def ensure_conversation(self, conversation_id: str | None, title: str = "New chat") -> Dict[str, Any]:
        if conversation_id:
            existing = self.get_conversation_summary(conversation_id)
            if existing is not None:
                return existing
        return self.create_conversation(conversation_id=conversation_id, title=title)

    def get_conversation_summary(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        self.purge_expired_conversations()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count,
                    (
                        SELECT content_masked
                        FROM messages
                        WHERE conversation_id = c.id
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT 1
                    ) AS last_message_preview
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                """,
                (conversation_id,),
            ).fetchone()

        if row is None:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": int(row["message_count"] or 0),
            "last_message_preview": _preview_from_content(str(row["last_message_preview"] or "")),
        }

    def list_conversations(self) -> List[Dict[str, Any]]:
        self.purge_expired_conversations()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count,
                    (
                        SELECT content_masked
                        FROM messages
                        WHERE conversation_id = c.id
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT 1
                    ) AS last_message_preview
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id, c.title, c.created_at, c.updated_at
                ORDER BY c.updated_at DESC, c.created_at DESC
                """
            ).fetchall()

        return [
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "message_count": int(row["message_count"] or 0),
                "last_message_preview": _preview_from_content(str(row["last_message_preview"] or "")),
            }
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        summary = self.get_conversation_summary(conversation_id)
        if summary is None:
            return None

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    role,
                    content_masked,
                    status,
                    risk_score,
                    labels_json,
                    classification_json,
                    reasons_json,
                    provider,
                    model,
                    usage_json,
                    created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages: List[Dict[str, Any]] = []
        for row in rows:
            messages.append(
                {
                    "id": row["id"],
                    "role": row["role"],
                    "content": row["content_masked"],
                    "status": row["status"],
                    "risk_score": row["risk_score"],
                    "labels": _deserialize_json(row["labels_json"], []),
                    "classification": _deserialize_json(row["classification_json"], {}),
                    "reasons": _deserialize_json(row["reasons_json"], []),
                    "provider": row["provider"],
                    "model": row["model"],
                    "usage": _deserialize_json(row["usage_json"], None),
                    "created_at": row["created_at"],
                }
            )

        detail = dict(summary)
        detail["messages"] = messages
        return detail

    def get_langchain_history(self, conversation_id: str) -> List[Dict[str, str]]:
        self.purge_expired_conversations()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content_masked
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()

        history: List[Dict[str, str]] = []
        for row in rows:
            role = str(row["role"] or "").strip().lower()
            if role not in {"user", "assistant", "system"}:
                continue
            history.append({"role": role, "content": str(row["content_masked"] or "")})
        return history

    def persist_turn(
        self,
        *,
        conversation_id: str | None,
        user_content: str,
        assistant_content: str,
        assistant_status: str,
        risk_score: float | None = None,
        labels: Iterable[str] | None = None,
        classification: Dict[str, Any] | None = None,
        reasons: Iterable[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
        usage: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        self.purge_expired_conversations()
        now = _utc_now()
        conversation_summary = self.ensure_conversation(conversation_id, title="New chat")
        conversation_key = str(conversation_summary["id"])
        current_title = str(conversation_summary["title"] or "New chat")
        derived_title = (
            _title_from_masked_content(user_content)
            if current_title.strip().lower() == "new chat"
            else current_title
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id,
                    conversation_id,
                    role,
                    content_masked,
                    status,
                    risk_score,
                    labels_json,
                    classification_json,
                    reasons_json,
                    provider,
                    model,
                    usage_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    conversation_key,
                    "user",
                    user_content,
                    "submitted",
                    risk_score,
                    _serialize_json(list(labels or [])),
                    _serialize_json(classification or {}),
                    _serialize_json(list(reasons or [])),
                    None,
                    None,
                    None,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO messages (
                    id,
                    conversation_id,
                    role,
                    content_masked,
                    status,
                    risk_score,
                    labels_json,
                    classification_json,
                    reasons_json,
                    provider,
                    model,
                    usage_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    conversation_key,
                    "assistant",
                    assistant_content,
                    assistant_status,
                    None,
                    _serialize_json([]),
                    _serialize_json({}),
                    _serialize_json([]),
                    provider,
                    model,
                    _serialize_json(usage) if usage is not None else None,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (derived_title, now, conversation_key),
            )

        summary = self.get_conversation_summary(conversation_key)
        if summary is None:
            raise RuntimeError(f"Failed to read back conversation {conversation_key}")
        return summary
