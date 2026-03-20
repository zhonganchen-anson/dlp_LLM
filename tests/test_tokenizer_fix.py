from __future__ import annotations

import json
import platform
import sys
import types
from unittest.mock import patch

from src.pii.gliner_mask import GlinerPIIMasker, _load_torch_module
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


def test_gliner_masker_applies_tokenizer_fix_before_loading_model(tmp_path) -> None:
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

    model_dir = tmp_path / "gliner_pii"
    model_dir.mkdir()

    with patch.dict(sys.modules, {"gliner": fake_gliner_module}, clear=False):
        with patch(
            "src.pii.gliner_mask.ensure_gliner_tokenizer_mistral_regex_fix",
            lambda: load_events.append("fix"),
        ):
            with patch(
                "src.pii.gliner_mask._load_torch_module",
                lambda: load_events.append("torch"),
            ):
                with patch("src.pii.gliner_mask._cuda_available", lambda: False):
                    masker = GlinerPIIMasker(
                        model_name_or_path=str(model_dir.resolve()),
                    )

    assert load_events == ["torch", "fix", "load"]
    assert masker.backend == "gliner"


def test_load_torch_module_uses_windows_platform_workaround(monkeypatch) -> None:
    fake_torch = types.ModuleType("torch")
    original_machine = platform.machine
    original_processor = platform.processor
    original_system = platform.system
    original_uname = platform.uname
    captured: dict[str, str] = {}

    monkeypatch.setattr("src.pii.gliner_mask.sys.platform", "win32")
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def _fake_import_module(name: str) -> types.ModuleType:
        assert name == "torch"
        captured["system"] = platform.system()
        captured["machine"] = platform.machine()
        uname = platform.uname()
        captured["uname_machine"] = getattr(uname, "machine")
        captured["uname_processor"] = getattr(uname, "processor")
        return fake_torch

    monkeypatch.setattr("src.pii.gliner_mask.importlib.import_module", _fake_import_module)

    assert _load_torch_module() is fake_torch
    assert captured == {
        "system": "Windows",
        "machine": "AMD64",
        "uname_machine": "AMD64",
        "uname_processor": "AMD64",
    }
    assert platform.machine is original_machine
    assert platform.processor is original_processor
    assert platform.system is original_system
    assert platform.uname is original_uname
