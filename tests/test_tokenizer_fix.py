from __future__ import annotations

import json
import sys
import types

from src.pii.gliner_mask import GlinerPIIMasker
from src.utils.tokenizers import load_tokenizer_with_mistral_regex_fix


def test_load_tokenizer_with_mistral_regex_fix_applies_patch_for_local_deberta(tmp_path) -> None:
    import tokenizers

    model_dir = tmp_path / "prompt_injection_model"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"_name_or_path": "microsoft/mdeberta-v3-base"}),
        encoding="utf-8",
    )

    class DebertaV2Tokenizer:
        def __init__(self) -> None:
            tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
            self.backend_tokenizer = tokenizer
            self.fix_mistral_regex = False
            self.vocab_size = 128000
            self.init_kwargs = {}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*_args: object, **kwargs: object) -> DebertaV2Tokenizer:
            if kwargs.get("fix_mistral_regex") is True:
                raise TypeError("multiple values for keyword argument 'fix_mistral_regex'")
            return DebertaV2Tokenizer()

    tokenizer = load_tokenizer_with_mistral_regex_fix(
        str(model_dir.resolve()),
        auto_tokenizer_cls=_FakeAutoTokenizer,
        local_files_only=True,
    )

    assert getattr(tokenizer, "fix_mistral_regex", False) is True
    assert "Split(" in str(tokenizer.backend_tokenizer.pre_tokenizer)


def test_load_tokenizer_with_mistral_regex_fix_can_skip_manual_patch(tmp_path) -> None:
    import tokenizers

    model_dir = tmp_path / "prompt_injection_model"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"_name_or_path": "microsoft/deberta-v3-base"}),
        encoding="utf-8",
    )

    class DebertaV2Tokenizer:
        def __init__(self) -> None:
            tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
            self.backend_tokenizer = tokenizer
            self.fix_mistral_regex = False
            self.vocab_size = 128100
            self.init_kwargs = {}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*_args: object, **kwargs: object) -> DebertaV2Tokenizer:
            if kwargs.get("fix_mistral_regex") is True:
                raise TypeError("multiple values for keyword argument 'fix_mistral_regex'")
            return DebertaV2Tokenizer()

    tokenizer = load_tokenizer_with_mistral_regex_fix(
        str(model_dir.resolve()),
        auto_tokenizer_cls=_FakeAutoTokenizer,
        local_files_only=True,
        apply_manual_fix=False,
    )

    assert getattr(tokenizer, "fix_mistral_regex", False) is False
    assert "Split(" not in str(tokenizer.backend_tokenizer.pre_tokenizer)


def test_gliner_masker_applies_tokenizer_fix_before_loading_model(
    monkeypatch,
    tmp_path,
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

    model_dir = tmp_path / "gliner_pii"
    model_dir.mkdir()

    masker = GlinerPIIMasker(
        model_name_or_path=str(model_dir.resolve()),
    )

    assert load_events == ["fix", "load"]
    assert masker.backend == "gliner"
