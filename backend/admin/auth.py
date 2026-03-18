"""Admin email/password authentication backed by a YAML file."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_ADMIN_AUTH_PATH = Path("configs/admin_auth.yml")
DEFAULT_PBKDF2_ITERATIONS = 390_000
PASSWORD_HASH_SCHEME = "pbkdf2_sha256"


def normalize_admin_email(email: str) -> str:
    return (email or "").strip().lower()


def hash_password(
    password: str,
    *,
    iterations: int = DEFAULT_PBKDF2_ITERATIONS,
    salt: bytes | None = None,
) -> str:
    if iterations <= 0:
        raise ValueError("Password hash iterations must be positive.")
    if salt is None:
        salt = secrets.token_bytes(16)
    password_bytes = (password or "").encode("utf-8")
    digest = hashlib.pbkdf2_hmac("sha256", password_bytes, salt, iterations)
    return (
        f"{PASSWORD_HASH_SCHEME}"
        f"${iterations}"
        f"${base64.b64encode(salt).decode('ascii')}"
        f"${base64.b64encode(digest).decode('ascii')}"
    )


def verify_password(password: str, encoded_hash: str) -> bool:
    try:
        scheme, raw_iterations, raw_salt, raw_digest = (encoded_hash or "").split("$", 3)
        if scheme != PASSWORD_HASH_SCHEME:
            return False
        iterations = int(raw_iterations)
        salt = base64.b64decode(raw_salt.encode("ascii"), validate=True)
        expected_digest = base64.b64decode(raw_digest.encode("ascii"), validate=True)
    except (TypeError, ValueError):
        return False

    candidate_digest = hashlib.pbkdf2_hmac(
        "sha256",
        (password or "").encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate_digest, expected_digest)


@dataclass(frozen=True)
class AdminUser:
    email: str
    password_hash: str
    active: bool = True


class AdminAuthStore:
    """Reads and validates admin credentials from a file-backed config."""

    def __init__(self, path: str | Path | None = None) -> None:
        resolved_path = path or os.getenv("DLP_ADMIN_AUTH_PATH") or DEFAULT_ADMIN_AUTH_PATH
        self.path = Path(resolved_path)

    def _load_users(self) -> Dict[str, AdminUser]:
        if not self.path.exists():
            raise FileNotFoundError(f"Admin auth file not found: {self.path}")

        with self.path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}

        if not isinstance(raw, dict):
            raise ValueError("Admin auth file must be a mapping.")

        raw_admins = raw.get("admins", [])
        if not isinstance(raw_admins, list):
            raise ValueError("Admin auth file 'admins' must be a list.")

        users: Dict[str, AdminUser] = {}
        for index, item in enumerate(raw_admins, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Admin auth entry #{index} must be a mapping.")
            email = normalize_admin_email(str(item.get("email", "")))
            password_hash = str(item.get("password_hash", "")).strip()
            active = bool(item.get("active", True))
            if not email:
                raise ValueError(f"Admin auth entry #{index} is missing an email.")
            if not password_hash:
                raise ValueError(f"Admin auth entry #{index} is missing a password_hash.")
            if email in users:
                raise ValueError(f"Duplicate admin email after normalization: {email}")
            users[email] = AdminUser(email=email, password_hash=password_hash, active=active)
        return users

    def authenticate(self, email: str, password: str) -> AdminUser | None:
        users = self._load_users()
        candidate = users.get(normalize_admin_email(email))
        if candidate is None or not candidate.active:
            return None
        if not verify_password(password, candidate.password_hash):
            return None
        return candidate

    def is_active_email(self, email: str) -> bool:
        users = self._load_users()
        candidate = users.get(normalize_admin_email(email))
        return bool(candidate and candidate.active)
