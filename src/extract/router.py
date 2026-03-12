"""Attachment extraction router with per-file provenance chunks."""

from __future__ import annotations

import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.extract.archive import safe_extract_zip
from src.extract.email_eml import extract_eml_text
from src.extract.ocr import extract_image_text
from src.extract.office import extract_docx_text, extract_pptx_text, extract_xlsx_text
from src.extract.pdf import extract_pdf_text
from src.extract.text_basic import extract_text_basic
from src.utils.limits import ExtractionLimits


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
OFFICE_DOCX_EXTENSIONS = {".docx"}
OFFICE_PPTX_EXTENSIONS = {".pptx"}
OFFICE_XLSX_EXTENSIONS = {".xlsx", ".xlsm"}
TEXTUAL_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".yaml",
    ".yml",
    ".log",
}


@dataclass
class TextChunk:
    file: str
    location: str
    chunk_index: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileExtraction:
    file: str
    file_type: str
    status: str
    chunks: List[TextChunk] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunks"] = [chunk.to_dict() for chunk in self.chunks]
        return out


def _detect_type(path: Path) -> str:
    extension = path.suffix.lower()
    try:
        header = path.read_bytes()[:8]
    except Exception:
        header = b""

    if header.startswith(b"%PDF"):
        return "pdf"
    if header.startswith(b"PK\x03\x04") and extension == ".zip":
        return "zip"
    if extension == ".pdf":
        return "pdf"
    if extension in OFFICE_DOCX_EXTENSIONS:
        return "docx"
    if extension in OFFICE_PPTX_EXTENSIONS:
        return "pptx"
    if extension in OFFICE_XLSX_EXTENSIONS:
        return "xlsx"
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension == ".eml":
        return "eml"
    if extension == ".msg":
        return "msg"
    if extension == ".zip":
        return "zip"
    if extension in TEXTUAL_EXTENSIONS:
        return "text"
    return "unknown"


def _split_text(text: str, max_chunk_chars: int) -> List[str]:
    chunks: List[str] = []
    clean = text.strip()
    if not clean:
        return chunks

    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chunk_chars)
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _to_chunks(
    file_name: str,
    segments: List[Tuple[str, str]],
    max_chunk_chars: int,
) -> List[TextChunk]:
    chunks: List[TextChunk] = []
    for location, text in segments:
        split = _split_text(text, max_chunk_chars=max_chunk_chars)
        for idx, chunk_text in enumerate(split):
            chunks.append(
                TextChunk(
                    file=file_name,
                    location=location,
                    chunk_index=idx,
                    text=chunk_text,
                )
            )
    return chunks


def extract_file(
    path: Path,
    policy: Dict[str, Any],
    archive_depth: int = 0,
    display_name: str | None = None,
) -> List[FileExtraction]:
    limits = ExtractionLimits.from_policy(policy)
    file_name = display_name or path.name
    detected_type = _detect_type(path)
    deadline = time.time() + limits.max_file_seconds if limits.max_file_seconds > 0 else None

    if detected_type == "zip":
        with tempfile.TemporaryDirectory(prefix="dlp_zip_") as temp_dir:
            temp_root = Path(temp_dir)
            outcome = safe_extract_zip(
                zip_path=path,
                output_dir=temp_root,
                max_files=limits.max_zip_files,
                max_total_uncompressed_bytes=limits.max_zip_total_uncompressed_bytes,
                max_single_file_bytes=limits.max_zip_single_file_bytes,
                max_depth=limits.max_zip_depth,
                current_depth=archive_depth,
            )
            results: List[FileExtraction] = [
                FileExtraction(
                    file=file_name,
                    file_type="zip",
                    status=outcome.status,
                    chunks=[],
                    warnings=outcome.warnings,
                )
            ]
            if outcome.status in {"ok", "partial"}:
                for extracted_path in sorted(outcome.extracted_paths):
                    relative = extracted_path.relative_to(temp_root).as_posix()
                    nested_name = f"{file_name}::{relative}"
                    results.extend(
                        extract_file(
                            extracted_path,
                            policy=policy,
                            archive_depth=archive_depth + 1,
                            display_name=nested_name,
                        )
                    )
            return results

    try:
        if detected_type == "pdf":
            segments, status, warnings = extract_pdf_text(
                path, max_chars=limits.max_chars_per_file, deadline=deadline
            )
        elif detected_type == "docx":
            segments, status, warnings = extract_docx_text(
                path, max_chars=limits.max_chars_per_file, deadline=deadline
            )
        elif detected_type == "pptx":
            segments, status, warnings = extract_pptx_text(
                path, max_chars=limits.max_chars_per_file, deadline=deadline
            )
        elif detected_type == "xlsx":
            segments, status, warnings = extract_xlsx_text(
                path,
                max_chars=limits.max_chars_per_file,
                max_cells_per_sheet=limits.max_cells_per_sheet,
                deadline=deadline,
            )
        elif detected_type == "image":
            segments, status, warnings = extract_image_text(path, max_chars=limits.max_chars_per_file)
        elif detected_type == "eml":
            segments, status, warnings = extract_eml_text(path, max_chars=limits.max_chars_per_file)
        elif detected_type == "msg":
            segments, status, warnings = [], "unsupported_or_encrypted", ["msg_not_supported"]
        else:
            segments, status, warnings = extract_text_basic(path, max_chars=limits.max_chars_per_file)
    except Exception as exc:  # pragma: no cover - defensive guard
        return [
            FileExtraction(
                file=file_name,
                file_type=detected_type,
                status="error",
                chunks=[],
                warnings=[f"extractor_error:{type(exc).__name__}"],
                error=str(exc),
            )
        ]

    return [
        FileExtraction(
            file=file_name,
            file_type=detected_type,
            status=status,
            chunks=_to_chunks(file_name, segments, max_chunk_chars=limits.max_chunk_chars),
            warnings=warnings,
        )
    ]


def extract_attachments(input_dir: str | Path, policy: Dict[str, Any]) -> List[FileExtraction]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")

    all_files = sorted([p for p in root.iterdir() if p.is_file()], key=lambda p: p.name.lower())
    attachments = [path for path in all_files if path.name.lower() != "prompt.txt"]

    results: List[FileExtraction] = []
    for attachment in attachments:
        results.extend(extract_file(attachment, policy=policy, archive_depth=0, display_name=attachment.name))
    return results

