from __future__ import annotations

import sys
import types
from pathlib import Path

from src.pii.gliner_mask import GlinerPIIMasker
from src.utils.tokenizers import load_tokenizer_with_mistral_regex_fix


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_tokenizer_with_mistral_regex_fix_applies_patch_for_local_deberta() -> None:
    tokenizer = load_tokenizer_with_mistral_regex_fix(
        str((REPO_ROOT / "models" / "prompt_injection_model").resolve()),
        local_files_only=True,
    )

    assert getattr(tokenizer, "fix_mistral_regex", False) is True
    assert "Split(" in str(tokenizer.backend_tokenizer.pre_tokenizer)


def test_gliner_masker_applies_tokenizer_fix_before_loading_model(
    monkeypatch,
) -> None:
    load_events: list[str] = []

    class _FakeModel:
        pass

    class _FakeGLiNER:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> _FakeModel:
            load_events.append("load")
            return _FakeModel()

    fake_gliner_module = types.ModuleType("gliner")
    fake_gliner_module.GLiNER = _FakeGLiNER

    monkeypatch.setitem(sys.modules, "gliner", fake_gliner_module)
    monkeypatch.setattr(
        "src.pii.gliner_mask.ensure_gliner_tokenizer_mistral_regex_fix",
        lambda: load_events.append("fix"),
    )
    monkeypatch.setattr("src.pii.gliner_mask._cuda_available", lambda: False)

    masker = GlinerPIIMasker(
        model_name_or_path=str((REPO_ROOT / "models" / "gliner_pii").resolve()),
    )

    assert load_events == ["fix", "load"]
    assert masker.backend == "gliner"
