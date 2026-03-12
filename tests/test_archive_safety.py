from pathlib import Path
from zipfile import ZipFile

from src.extract.archive import safe_extract_zip


def test_safe_extract_zip_respects_max_files(tmp_path: Path) -> None:
    zip_path = tmp_path / "many.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr("a.txt", "1")
        archive.writestr("b.txt", "2")
        archive.writestr("c.txt", "3")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = safe_extract_zip(
        zip_path=zip_path,
        output_dir=out_dir,
        max_files=2,
        max_total_uncompressed_bytes=10_000,
        max_single_file_bytes=1_000,
        max_depth=3,
        current_depth=0,
    )

    assert result.status == "zip_limits_exceeded"
    assert "max_zip_files_exceeded" in result.warnings[0]
    assert result.extracted_paths == []


def test_safe_extract_zip_blocks_path_traversal(tmp_path: Path) -> None:
    zip_path = tmp_path / "traversal.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr("../evil.txt", "blocked")
        archive.writestr("safe.txt", "ok")

    out_dir = tmp_path / "out2"
    out_dir.mkdir()
    result = safe_extract_zip(
        zip_path=zip_path,
        output_dir=out_dir,
        max_files=10,
        max_total_uncompressed_bytes=10_000,
        max_single_file_bytes=1_000,
        max_depth=3,
        current_depth=0,
    )

    assert result.status in {"ok", "partial"}
    assert (out_dir / "safe.txt").exists()
    assert not (tmp_path / "evil.txt").exists()

