from pathlib import Path
import time

import pytest

from src.extract.office import extract_xlsx_text


class _FakeSheet:
    title = "Sheet1"

    def iter_rows(self, values_only: bool = True):
        _ = values_only
        yield ("alpha", "beta")
        yield ("gamma", None)


class _FakeWorkbook:
    def __init__(self) -> None:
        self.worksheets = [_FakeSheet()]
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_extract_xlsx_text_closes_workbook_on_early_return(monkeypatch: pytest.MonkeyPatch) -> None:
    workbook = _FakeWorkbook()
    monkeypatch.setattr("src.extract.office.load_workbook", lambda **_kwargs: workbook)

    segments, status, warnings = extract_xlsx_text(
        Path("dummy.xlsx"),
        max_chars=300,
        max_cells_per_sheet=100,
        deadline=time.time() - 1,
    )

    assert status == "partial"
    assert "file_runtime_limit_exceeded" in warnings
    assert segments == []
    assert workbook.closed is True
