"""Basic extraction for plain text-ish files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Tuple


ExtractorReturn = Tuple[List[Tuple[str, str]], str, List[str]]

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".yaml",
    ".yml",
    ".log",
}


def _is_probably_binary(data: bytes) -> bool:
    if not data:
        return False
    null_ratio = data.count(b"\x00") / len(data)
    if null_ratio > 0.01:
        return True
    printable = sum(1 for byte in data if 32 <= byte <= 126 or byte in (9, 10, 13))
    return (printable / len(data)) < 0.75


def _decode_best_effort(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _normalize_json(raw_text: str) -> str:
    try:
        obj = json.loads(raw_text)
        return json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True)
    except Exception:
        return raw_text


def _strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)).strip()


def extract_text_basic(path: Path, max_chars: int) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []

    try:
        data = path.read_bytes()
    except Exception as exc:
        return segments, "error", [f"file_read_error:{type(exc).__name__}"]

    is_known_text_extension = path.suffix.lower() in TEXT_EXTENSIONS
    if not is_known_text_extension and _is_probably_binary(data):
        return segments, "unsupported_or_encrypted", ["binary_or_unknown_format"]

    raw_text = _decode_best_effort(data)
    if path.suffix.lower() == ".json":
        raw_text = _normalize_json(raw_text)
    elif path.suffix.lower() in {".html", ".htm"}:
        raw_text = _strip_html(raw_text)

    text = raw_text[:max_chars]
    if len(raw_text) > max_chars:
        warnings.append("max_chars_per_file_reached")

    if not text.strip():
        return segments, "unsupported_or_encrypted", ["empty_text_after_decode"]

    segments.append(("text:body", text))
    status = "truncated" if "max_chars_per_file_reached" in warnings else "ok"
    return segments, status, warnings

