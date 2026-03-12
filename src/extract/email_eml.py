"""EML extraction for subject and plain text body."""

from __future__ import annotations

import email
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import List, Tuple


ExtractorReturn = Tuple[List[Tuple[str, str]], str, List[str]]


def _strip_html(html: str) -> str:
    no_script = re.sub(r"<(script|style)\b.*?>.*?</\1>", " ", html, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", no_script)
    return re.sub(r"\s+", " ", text).strip()


def extract_eml_text(path: Path, max_chars: int) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []
    try:
        message = BytesParser(policy=policy.default).parse(path.open("rb"))
    except Exception as exc:
        return segments, "error", [f"eml_parse_error:{type(exc).__name__}"]

    subject = message.get("subject", "")
    if subject:
        segments.append(("eml:subject", str(subject)[:max_chars]))

    bodies: List[str] = []
    if message.is_multipart():
        for part in message.walk():
            content_type = (part.get_content_type() or "").lower()
            if content_type == "text/plain":
                try:
                    bodies.append(part.get_content())
                except Exception:
                    continue
            elif content_type == "text/html" and not bodies:
                try:
                    bodies.append(_strip_html(part.get_content()))
                except Exception:
                    continue
    else:
        payload = message.get_content()
        if isinstance(payload, str):
            if "html" in (message.get_content_type() or "").lower():
                bodies.append(_strip_html(payload))
            else:
                bodies.append(payload)

    body = "\n".join([b for b in bodies if b]).strip()
    if body:
        segments.append(("eml:body", body[:max_chars]))

    status = "ok" if segments else "unsupported_or_encrypted"
    return segments, status, warnings

