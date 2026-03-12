"""Typed extraction limits derived from policy config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class ExtractionLimits:
    max_chars_per_file: int = 200_000
    max_chunk_chars: int = 1_500
    max_cells_per_sheet: int = 4_000
    max_file_seconds: int = 20
    max_zip_files: int = 200
    max_zip_depth: int = 3
    max_zip_total_uncompressed_mb: int = 40
    max_zip_single_file_mb: int = 8

    @property
    def max_zip_total_uncompressed_bytes(self) -> int:
        return int(self.max_zip_total_uncompressed_mb * 1024 * 1024)

    @property
    def max_zip_single_file_bytes(self) -> int:
        return int(self.max_zip_single_file_mb * 1024 * 1024)

    @classmethod
    def from_policy(cls, policy: Dict[str, Any]) -> "ExtractionLimits":
        ext = policy.get("extraction", {})
        return cls(
            max_chars_per_file=int(ext.get("max_chars_per_file", cls.max_chars_per_file)),
            max_chunk_chars=int(ext.get("max_chunk_chars", cls.max_chunk_chars)),
            max_cells_per_sheet=int(ext.get("max_cells_per_sheet", cls.max_cells_per_sheet)),
            max_file_seconds=int(ext.get("max_file_seconds", cls.max_file_seconds)),
            max_zip_files=int(ext.get("max_zip_files", cls.max_zip_files)),
            max_zip_depth=int(ext.get("max_zip_depth", cls.max_zip_depth)),
            max_zip_total_uncompressed_mb=int(
                ext.get("max_zip_total_uncompressed_mb", cls.max_zip_total_uncompressed_mb)
            ),
            max_zip_single_file_mb=int(
                ext.get("max_zip_single_file_mb", cls.max_zip_single_file_mb)
            ),
        )

