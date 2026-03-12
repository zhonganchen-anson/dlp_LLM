"""PDF text extraction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - import failure handled gracefully
    PdfReader = None  # type: ignore


ExtractorReturn = Tuple[List[Tuple[str, str]], str, List[str]]


def extract_pdf_text(path: Path, max_chars: int, deadline: float | None = None) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []

    if PdfReader is None:
        return segments, "error", ["pypdf_not_available"]

    try:
        reader = PdfReader(str(path))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:
                return segments, "unsupported_or_encrypted", ["encrypted_pdf"]
    except Exception as exc:
        return segments, "error", [f"pdf_open_error:{type(exc).__name__}"]

    total_chars = 0
    for idx, page in enumerate(reader.pages):
        if deadline and time.time() > deadline:
            warnings.append("file_runtime_limit_exceeded")
            return segments, "partial", warnings

        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
            warnings.append(f"page_extract_failed:{idx + 1}")

        if not text:
            continue

        if total_chars + len(text) > max_chars:
            allowed = max(0, max_chars - total_chars)
            if allowed > 0:
                segments.append((f"page:{idx + 1}", text[:allowed]))
            warnings.append("max_chars_per_file_reached")
            return segments, "truncated", warnings

        segments.append((f"page:{idx + 1}", text))
        total_chars += len(text)

    status = "ok" if segments else "unsupported_or_encrypted"
    return segments, status, warnings

