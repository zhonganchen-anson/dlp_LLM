"""Prompt-injection scoring with local text-classification models."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, MutableMapping

from src.utils.tokenizers import load_tokenizer_with_mistral_regex_fix


LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = "models/prompt_injection_model"
MAX_TOKENS = 512


def _is_retryable_model_runtime_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "mat1 and mat2 must have the same dtype" in message
        or "expected mat1 and mat2 to have the same dtype" in message
        or ("expected scalar type" in message and "but found" in message)
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_output(raw: Any) -> list[Dict[str, Any]]:
    if isinstance(raw, dict):
        return [raw]
    if not isinstance(raw, list):
        return []
    if not raw:
        return []
    if isinstance(raw[0], dict):
        return list(raw)
    if isinstance(raw[0], list):
        first = raw[0]
        if all(isinstance(item, dict) for item in first):
            return list(first)
    return []


def _extract_attack_probability(label_probabilities: Dict[str, float]) -> float:
    if not label_probabilities:
        return 0.0

    attack_keywords = ("attack", "inject", "injection", "malicious", "jailbreak", "unsafe")
    safe_keywords = ("safe", "benign", "clean", "normal", "allow")

    attack_scores: list[float] = []
    safe_scores: list[float] = []
    label1_scores: list[float] = []

    for label, score in label_probabilities.items():
        lowered = label.strip().lower()
        prob = _clamp01(score)
        if any(keyword in lowered for keyword in attack_keywords):
            attack_scores.append(prob)
        if any(keyword in lowered for keyword in safe_keywords):
            safe_scores.append(prob)
        if re.fullmatch(r"label[_\s-]*1", lowered):
            label1_scores.append(prob)

    if attack_scores:
        return _clamp01(max(attack_scores))
    if label1_scores:
        return _clamp01(max(label1_scores))
    if safe_scores:
        return _clamp01(1.0 - max(safe_scores))

    return _clamp01(max(label_probabilities.values()))


@dataclass
class PromptInjectionConfig:
    model_name: str = DEFAULT_MODEL_DIR
    max_tokens: int = MAX_TOKENS
    local_files_only: bool = True
    force_cuda: bool = False


class PromptInjectionClassifier:
    """Local prompt-injection classifier wrapper."""

    def __init__(self, config: PromptInjectionConfig | None = None):
        self.config = config or PromptInjectionConfig()
        self._pipeline = None
        self._loaded_device = "cpu"
        self._loaded_model_name = self.config.model_name

    @property
    def loaded_device(self) -> str:
        return self._loaded_device

    @property
    def loaded_model_name(self) -> str:
        return self._loaded_model_name

    def load(self) -> None:
        if self._pipeline is not None:
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError("transformers and torch are required for prompt-injection scoring.") from exc

        use_cuda = bool(torch.cuda.is_available())
        if self.config.force_cuda and not use_cuda:
            raise RuntimeError("DLP_FORCE_CUDA=true but CUDA is unavailable for prompt-injection scoring.")
        try:
            self._load_pipeline(
                use_cuda=use_cuda,
                torch_module=torch,
                auto_model_cls=AutoModelForSequenceClassification,
                auto_tokenizer_cls=AutoTokenizer,
                pipeline_factory=pipeline,
            )
        except Exception as exc:
            if not use_cuda or self.config.force_cuda:
                raise
            LOGGER.warning(
                "Failed to load prompt-injection classifier on cuda: %s. Retrying on CPU.",
                exc,
            )
            self._load_pipeline(
                use_cuda=False,
                torch_module=torch,
                auto_model_cls=AutoModelForSequenceClassification,
                auto_tokenizer_cls=AutoTokenizer,
                pipeline_factory=pipeline,
            )

    def _load_pipeline(
        self,
        *,
        use_cuda: bool,
        torch_module: Any,
        auto_model_cls: Any,
        auto_tokenizer_cls: Any,
        pipeline_factory: Any,
    ) -> None:
        tokenizer = load_tokenizer_with_mistral_regex_fix(
            self.config.model_name,
            auto_tokenizer_cls=auto_tokenizer_cls,
            local_files_only=self.config.local_files_only,
            apply_manual_fix=False,
        )
        model = auto_model_cls.from_pretrained(
            self.config.model_name,
            local_files_only=self.config.local_files_only,
        )
        # Keep model weights in float32 to avoid mixed fp16/fp32 matmul failures.
        model = model.to(dtype=torch_module.float32)
        model.eval()
        device_index = 0 if use_cuda else -1
        self._pipeline = pipeline_factory(
            task="text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device_index,
        )
        self._loaded_device = "cuda" if use_cuda else "cpu"
        self._loaded_model_name = self.config.model_name

    def _reload_current_model_on_cpu(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError("transformers and torch are required for prompt-injection scoring.") from exc

        self._pipeline = None
        self._load_pipeline(
            use_cuda=False,
            torch_module=torch,
            auto_model_cls=AutoModelForSequenceClassification,
            auto_tokenizer_cls=AutoTokenizer,
            pipeline_factory=pipeline,
        )

    def _run_pipeline(self, masked_text: str) -> Any:
        assert self._pipeline is not None
        return self._pipeline(
            masked_text or "",
            truncation=True,
            max_length=self.config.max_tokens,
            top_k=None,
        )

    def _require_loaded(self) -> None:
        if self._pipeline is None:
            self.load()

    def predict_label_probabilities(self, masked_text: str) -> Dict[str, float]:
        self._require_loaded()
        try:
            raw = self._run_pipeline(masked_text)
        except RuntimeError as exc:
            if self._loaded_device != "cuda" or not _is_retryable_model_runtime_error(exc) or self.config.force_cuda:
                raise
            LOGGER.warning(
                "Retrying prompt-injection classifier inference on CPU after CUDA runtime failure: %s",
                exc,
            )
            self._reload_current_model_on_cpu()
            raw = self._run_pipeline(masked_text)
        rows = _normalize_output(raw)
        normalized: MutableMapping[str, float] = {}
        for row in rows:
            label = str(row.get("label", "")).strip() or "UNKNOWN"
            score = _clamp01(float(row.get("score", 0.0)))
            normalized[label] = max(normalized.get(label, 0.0), score)
        return dict(normalized)

    def analyze_text(self, masked_text: str) -> Dict[str, object]:
        probs = self.predict_label_probabilities(masked_text)
        top_label = "UNKNOWN"
        if probs:
            top_label = max(probs.items(), key=lambda item: item[1])[0]
        attack_probability = _extract_attack_probability(probs)
        return {
            "prompt_attack_probability": attack_probability,
            "prompt_attack_label": top_label,
            "prompt_attack_label_probabilities": probs,
        }


class SafeFallbackPromptInjectionClassifier(PromptInjectionClassifier):
    """Fallback classifier used when model loading is unavailable."""

    def load(self) -> None:
        self._loaded_device = "cpu"
        self._loaded_model_name = "safe_fallback"

    def predict_label_probabilities(self, masked_text: str) -> Dict[str, float]:
        _ = masked_text
        return {"SAFE": 1.0}


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CLASSIFIER: PromptInjectionClassifier | None = None


def build_local_prompt_injection_classifier(
    model_dir: str | Path,
    *,
    force_cuda: bool = False,
) -> PromptInjectionClassifier:
    model_path = Path(model_dir).resolve()
    if not model_path.exists() or not model_path.is_dir():
        raise FileNotFoundError(f"Local prompt-injection model directory not found: {model_path}")

    classifier = PromptInjectionClassifier(
        config=PromptInjectionConfig(
            model_name=str(model_path),
            local_files_only=True,
            force_cuda=force_cuda,
        )
    )
    classifier.load()
    return classifier


def get_default_prompt_injection_classifier() -> PromptInjectionClassifier:
    global _DEFAULT_CLASSIFIER
    with _DEFAULT_LOCK:
        if _DEFAULT_CLASSIFIER is not None:
            return _DEFAULT_CLASSIFIER

        classifier = PromptInjectionClassifier()
        try:
            classifier.load()
            LOGGER.info(
                "Loaded prompt-injection model=%s device=%s",
                classifier.loaded_model_name,
                classifier.loaded_device,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.warning(
                "Failed to load prompt-injection classifier (%s). Falling back to safe-only mode.",
                exc,
            )
            classifier = SafeFallbackPromptInjectionClassifier()
            classifier.load()

        _DEFAULT_CLASSIFIER = classifier
        return _DEFAULT_CLASSIFIER


def analyze_prompt_injection(masked_text: str) -> Dict[str, object]:
    return get_default_prompt_injection_classifier().analyze_text(masked_text)
