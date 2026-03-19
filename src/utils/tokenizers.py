"""Tokenizer loading helpers with a DeBERTa regex compatibility fix."""

from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


_TRANSFORMERS_TOKENIZER_LOGGER = "transformers.tokenization_utils_tokenizers"
_GLINER_PATCH_SENTINEL = "_dlp_mistral_regex_fix_installed"
_GLINER_PATCH_LOCK = threading.Lock()
_FIXED_PRETOKENIZER_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _is_fix_mistral_regex_duplicate_bug(exc: Exception) -> bool:
    return isinstance(exc, TypeError) and (
        "multiple values for keyword argument 'fix_mistral_regex'" in str(exc)
    )


@contextmanager
def _silence_transformers_tokenizer_warning() -> Iterator[None]:
    logger = logging.getLogger(_TRANSFORMERS_TOKENIZER_LOGGER)
    previous_level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(previous_level)


def _source_hints(pretrained_model_name_or_path: Any) -> tuple[str, ...]:
    hints = [str(pretrained_model_name_or_path)]
    try:
        candidate_path = Path(pretrained_model_name_or_path).resolve()
    except (TypeError, OSError, RuntimeError):
        candidate_path = None

    if candidate_path is None or not candidate_path.exists() or not candidate_path.is_dir():
        return tuple(hints)

    for filename in ("config.json", "tokenizer_config.json", "gliner_config.json"):
        config_path = candidate_path / filename
        if not config_path.is_file():
            continue
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("_name_or_path", "name_or_path", "model_name"):
            value = payload.get(key)
            if isinstance(value, str) and value not in hints:
                hints.append(value)
    return tuple(hints)


def _should_apply_manual_fix(tokenizer: Any, pretrained_model_name_or_path: Any) -> bool:
    if type(tokenizer).__name__ != "DebertaV2Tokenizer":
        return False

    for hint in _source_hints(pretrained_model_name_or_path):
        lowered = hint.lower()
        if "mdeberta-v3" in lowered or "deberta-v3" in lowered:
            return True

    try:
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    except (TypeError, ValueError):
        vocab_size = 0
    return vocab_size >= 128000


def apply_mistral_regex_fix(tokenizer: Any) -> Any:
    """Apply the fixed regex pre-tokenizer used by newer transformers releases."""
    if getattr(tokenizer, "fix_mistral_regex", False):
        return tokenizer

    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is None or getattr(backend_tokenizer, "pre_tokenizer", None) is None:
        return tokenizer

    import tokenizers

    split_pretokenizer = tokenizers.pre_tokenizers.Split(
        pattern=tokenizers.Regex(_FIXED_PRETOKENIZER_PATTERN),
        behavior="isolated",
    )
    current_pretokenizer = backend_tokenizer.pre_tokenizer

    if isinstance(current_pretokenizer, tokenizers.pre_tokenizers.Sequence):
        current_pretokenizer[0] = split_pretokenizer
    else:
        if isinstance(current_pretokenizer, tokenizers.pre_tokenizers.Metaspace):
            current_pretokenizer = tokenizers.pre_tokenizers.ByteLevel(
                add_prefix_space=False,
                use_regex=False,
            )
        backend_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
            [split_pretokenizer, current_pretokenizer]
        )

    setattr(tokenizer, "fix_mistral_regex", True)
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        init_kwargs["fix_mistral_regex"] = True
    return tokenizer


def load_tokenizer_with_mistral_regex_fix(
    pretrained_model_name_or_path: Any,
    *,
    auto_tokenizer_cls: Any = None,
    apply_manual_fix: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Load a tokenizer with the regex fix enabled.

    `transformers` 4.57.x currently raises a TypeError when `fix_mistral_regex`
    is passed for TokenizersBackend-based tokenizers, so fall back to a manual
    patch in that case.
    """
    if auto_tokenizer_cls is None:
        from transformers import AutoTokenizer

        auto_tokenizer_cls = AutoTokenizer

    try:
        return auto_tokenizer_cls.from_pretrained(
            pretrained_model_name_or_path,
            fix_mistral_regex=True,
            **kwargs,
        )
    except TypeError as exc:
        if not _is_fix_mistral_regex_duplicate_bug(exc):
            raise

    with _silence_transformers_tokenizer_warning():
        tokenizer = auto_tokenizer_cls.from_pretrained(pretrained_model_name_or_path, **kwargs)

    if apply_manual_fix and _should_apply_manual_fix(tokenizer, pretrained_model_name_or_path):
        return apply_mistral_regex_fix(tokenizer)
    return tokenizer


def ensure_gliner_tokenizer_mistral_regex_fix() -> None:
    """Patch GLiNER to route tokenizer loads through the compatibility helper."""
    try:
        from gliner.model import BaseGLiNER
    except Exception:
        return

    with _GLINER_PATCH_LOCK:
        if getattr(BaseGLiNER, _GLINER_PATCH_SENTINEL, False):
            return

        def _load_tokenizer_with_fix(cls, config: Any, model_dir: Path, cache_dir: Path | None = None):
            tokenizer_config_path = Path(model_dir) / "tokenizer_config.json"
            source = model_dir if tokenizer_config_path.is_file() else config.model_name
            tokenizer = load_tokenizer_with_mistral_regex_fix(
                source,
                cache_dir=cache_dir,
                local_files_only=True,
            )
            return cls._set_tokenizer_spec_tokens(tokenizer)

        BaseGLiNER._load_tokenizer = classmethod(_load_tokenizer_with_fix)
        setattr(BaseGLiNER, _GLINER_PATCH_SENTINEL, True)
