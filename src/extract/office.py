"""Office document extraction helpers (DOCX, PPTX, XLSX)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

try:
    import docx
except Exception:  # pragma: no cover
    docx = None  # type: ignore

try:
    from pptx import Presentation
except Exception:  # pragma: no cover
    Presentation = None  # type: ignore

try:
    from openpyxl import load_workbook
except Exception:  # pragma: no cover
    load_workbook = None  # type: ignore


ExtractorReturn = Tuple[List[Tuple[str, str]], str, List[str]]


def extract_docx_text(path: Path, max_chars: int, deadline: float | None = None) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []
    if docx is None:
        return segments, "error", ["python_docx_not_available"]

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        return segments, "error", [f"docx_open_error:{type(exc).__name__}"]

    total_chars = 0
    lines: List[str] = []
    for paragraph in document.paragraphs:
        if deadline and time.time() > deadline:
            warnings.append("file_runtime_limit_exceeded")
            break
        txt = (paragraph.text or "").strip()
        if txt:
            lines.append(txt)
            total_chars += len(txt) + 1
            if total_chars >= max_chars:
                warnings.append("max_chars_per_file_reached")
                break

    text = "\n".join(lines)[:max_chars]
    if text:
        segments.append(("docx:body", text))
    status = "ok" if text else "unsupported_or_encrypted"
    if "max_chars_per_file_reached" in warnings:
        status = "truncated"
    elif "file_runtime_limit_exceeded" in warnings and status == "ok":
        status = "partial"
    return segments, status, warnings


def extract_pptx_text(path: Path, max_chars: int, deadline: float | None = None) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []
    if Presentation is None:
        return segments, "error", ["python_pptx_not_available"]

    try:
        presentation = Presentation(str(path))
    except Exception as exc:
        return segments, "error", [f"pptx_open_error:{type(exc).__name__}"]

    total_chars = 0
    for slide_idx, slide in enumerate(presentation.slides, start=1):
        if deadline and time.time() > deadline:
            warnings.append("file_runtime_limit_exceeded")
            return segments, "partial", warnings

        slide_lines: List[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                slide_lines.append(shape.text.strip())

        slide_text = "\n".join([line for line in slide_lines if line])
        if not slide_text:
            continue
        if total_chars + len(slide_text) > max_chars:
            allowed = max(0, max_chars - total_chars)
            if allowed > 0:
                segments.append((f"slide:{slide_idx}", slide_text[:allowed]))
            warnings.append("max_chars_per_file_reached")
            return segments, "truncated", warnings

        segments.append((f"slide:{slide_idx}", slide_text))
        total_chars += len(slide_text)

    status = "ok" if segments else "unsupported_or_encrypted"
    return segments, status, warnings


def extract_xlsx_text(
    path: Path,
    max_chars: int,
    max_cells_per_sheet: int,
    deadline: float | None = None,
) -> ExtractorReturn:
    segments: List[Tuple[str, str]] = []
    warnings: List[str] = []
    if load_workbook is None:
        return segments, "error", ["openpyxl_not_available"]

    try:
        workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    except Exception as exc:
        return segments, "error", [f"xlsx_open_error:{type(exc).__name__}"]

    try:
        total_chars = 0
        for sheet in workbook.worksheets:
            if deadline and time.time() > deadline:
                warnings.append("file_runtime_limit_exceeded")
                return segments, "partial", warnings

            rows: List[str] = [f"sheet_name={sheet.title}"]
            cells_read = 0
            for row_idx, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                for col_idx, value in enumerate(row, start=1):
                    if value is None:
                        continue
                    value_text = str(value).strip()
                    if not value_text:
                        continue
                    cell_ref = f"{sheet.title}!R{row_idx}C{col_idx}"
                    line = f"{cell_ref}: {value_text}"
                    projected_len = total_chars + len(line) + 1
                    if projected_len > max_chars:
                        warnings.append("max_chars_per_file_reached")
                        break
                    rows.append(line)
                    total_chars = projected_len
                    cells_read += 1
                    if cells_read >= max_cells_per_sheet:
                        warnings.append(f"max_cells_per_sheet_reached:{sheet.title}")
                        break
                if (
                    cells_read >= max_cells_per_sheet
                    or total_chars >= max_chars
                    or (deadline and time.time() > deadline)
                ):
                    break

            text = "\n".join(rows).strip()[:max_chars]
            if text:
                segments.append((f"sheet:{sheet.title}", text))
            if total_chars >= max_chars:
                return segments, "truncated", warnings

        status = "ok" if segments else "unsupported_or_encrypted"
        if any(w.startswith("max_cells_per_sheet_reached") for w in warnings) and status == "ok":
            status = "partial"
        return segments, status, warnings
    finally:
        close_workbook = getattr(workbook, "close", None)
        if callable(close_workbook):
            close_workbook()
