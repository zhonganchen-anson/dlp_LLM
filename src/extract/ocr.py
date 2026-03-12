"""Image OCR extraction with graceful fallback when Tesseract is unavailable."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore

try:
    import pytesseract
    from pytesseract import TesseractNotFoundError
except Exception:  # pragma: no cover
    pytesseract = None  # type: ignore
    TesseractNotFoundError = RuntimeError  # type: ignore


ExtractorReturn = Tuple[List[Tuple[str, str]], str, List[str]]


def extract_image_text(path: Path, max_chars: int) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []

    if Image is None or pytesseract is None:
        return segments, "ocr_unavailable", ["ocr_dependencies_missing"]

    try:
        image = Image.open(path)
    except Exception as exc:
        return segments, "error", [f"image_open_error:{type(exc).__name__}"]

    try:
        text = pytesseract.image_to_string(image) or ""
    except TesseractNotFoundError:
        return segments, "ocr_unavailable", ["tesseract_not_installed"]
    except Exception as exc:
        return segments, "error", [f"ocr_error:{type(exc).__name__}"]

    text = text[:max_chars]
    if text.strip():
        segments.append(("image:ocr", text))
        return segments, "ok", warnings
    return segments, "partial", ["ocr_no_text_found"]

