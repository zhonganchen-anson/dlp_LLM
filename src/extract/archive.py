"""Safe ZIP extraction helpers with anti-zip-bomb limits."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List
from zipfile import ZipFile


@dataclass
class ZipExtractionOutcome:
    status: str
    extracted_paths: List[Path]
    warnings: List[str]


def _sanitize_zip_member(member_name: str) -> str | None:
    """Return safe relative member path or None if unsafe."""
    raw = member_name.replace("\\", "/").lstrip("/")
    candidate = Path(raw)
    if any(part in ("..", "") for part in candidate.parts):
        return None
    return candidate.as_posix()


def safe_extract_zip(
    zip_path: Path,
    output_dir: Path,
    max_files: int,
    max_total_uncompressed_bytes: int,
    max_single_file_bytes: int,
    max_depth: int,
    current_depth: int = 0,
) -> ZipExtractionOutcome:
    if current_depth >= max_depth:
        return ZipExtractionOutcome(
            status="max_zip_depth_exceeded",
            extracted_paths=[],
            warnings=["archive_depth_limit_reached"],
        )

    warnings: List[str] = []
    extracted: List[Path] = []

    try:
        with ZipFile(zip_path) as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if len(infos) > max_files:
                return ZipExtractionOutcome(
                    status="zip_limits_exceeded",
                    extracted_paths=[],
                    warnings=[f"max_zip_files_exceeded:{len(infos)}>{max_files}"],
                )

            total_uncompressed = 0
            for info in infos:
                safe_member = _sanitize_zip_member(info.filename)
                if safe_member is None:
                    warnings.append(f"skipped_unsafe_member:{info.filename}")
                    continue

                if info.flag_bits & 0x1:
                    warnings.append(f"skipped_encrypted_member:{safe_member}")
                    continue

                if info.file_size > max_single_file_bytes:
                    warnings.append(
                        f"skipped_large_member:{safe_member}:{info.file_size}>{max_single_file_bytes}"
                    )
                    continue

                total_uncompressed += info.file_size
                if total_uncompressed > max_total_uncompressed_bytes:
                    return ZipExtractionOutcome(
                        status="zip_limits_exceeded",
                        extracted_paths=extracted,
                        warnings=warnings
                        + [
                            "max_zip_total_uncompressed_bytes_exceeded"
                        ],
                    )

                target = output_dir / Path(safe_member)
                target.parent.mkdir(parents=True, exist_ok=True)

                with archive.open(info, mode="r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

                extracted.append(target)

    except Exception as exc:
        return ZipExtractionOutcome(
            status="error",
            extracted_paths=[],
            warnings=[f"zip_extract_error:{type(exc).__name__}"],
        )

    if not extracted:
        status = "unsupported_or_encrypted"
    elif warnings:
        status = "partial"
    else:
        status = "ok"

    return ZipExtractionOutcome(status=status, extracted_paths=extracted, warnings=warnings)

