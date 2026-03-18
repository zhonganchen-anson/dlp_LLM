"""Zero-shot business-sensitivity scoring with DeBERTa MNLI."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Sequence

from src.utils.tokenizers import load_tokenizer_with_mistral_regex_fix


LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "microsoft/deberta-v3-base-mnli"
FALLBACK_MODEL_NAMES: tuple[str, ...] = (
    "MoritzLaurer/DeBERTa-v3-base-mnli",
)
DEFAULT_CANDIDATE_LABELS: tuple[str, ...] = (
    "legal confidential",
    "financial sensitive",
    "internal strategy",
    "trade secret",
    "customer list / pricing",
    "safe",
)
SAFE_LABEL = "safe"
MAX_TOKENS = 512
DEFAULT_ACTION_THRESHOLDS: Dict[str, int] = {
    "warn": 40,
    "review": 60,
    "block": 80,
}


def _is_retryable_model_runtime_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "mat1 and mat2 must have the same dtype" in message
        or "expected mat1 and mat2 to have the same dtype" in message
        or ("expected scalar type" in message and "but found" in message)
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clamp100(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _normalize_action_thresholds(thresholds: Mapping[str, Any] | None = None) -> Dict[str, int]:
    merged: Dict[str, Any] = dict(DEFAULT_ACTION_THRESHOLDS)
    if thresholds is not None:
        merged.update(thresholds)
    try:
        warn = int(merged["warn"])
        review = int(merged["review"])
        block = int(merged["block"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Thresholds must define integer warn, review, and block values.") from exc
    if warn < 0 or review < 0 or block < 0 or block > 100:
        raise ValueError("Thresholds must be between 0 and 100.")
    if not (warn < review < block):
        raise ValueError("Thresholds must satisfy warn < review < block.")
    return {
        "warn": warn,
        "review": review,
        "block": block,
    }


def _action_from_risk_score(risk_score: int, thresholds: Mapping[str, Any] | None = None) -> str:
    normalized = _normalize_action_thresholds(thresholds)
    if risk_score >= normalized["block"]:
        return "BLOCK"
    if risk_score >= normalized["review"]:
        return "REVIEW"
    if risk_score >= normalized["warn"]:
        return "WARN"
    return "ALLOW"


@dataclass
class BusinessClassifierConfig:
    model_name: str = DEFAULT_MODEL_NAME
    fallback_model_names: Sequence[str] = FALLBACK_MODEL_NAMES
    candidate_labels: Sequence[str] = DEFAULT_CANDIDATE_LABELS
    safe_label: str = SAFE_LABEL
    max_tokens: int = MAX_TOKENS
    hypothesis_template: str = "This text is {}."
    local_files_only: bool = False
    force_cuda: bool = False


class BusinessSensitiveClassifier:
    """Wrapper around transformers zero-shot pipeline."""

    def __init__(self, config: BusinessClassifierConfig | None = None):
        self.config = config or BusinessClassifierConfig()
        self._tokenizer = None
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
        """Load tokenizer and zero-shot classifier."""
        if self._pipeline is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "transformers and torch are required for zero-shot classification."
            ) from exc

        use_cuda = bool(torch.cuda.is_available())
        if self.config.force_cuda and not use_cuda:
            raise RuntimeError("DLP_FORCE_CUDA=true but CUDA is unavailable for the business classifier.")
        candidates = [self.config.model_name]
        for fallback in self.config.fallback_model_names:
            if fallback not in candidates:
                candidates.append(fallback)

        last_error: Exception | None = None
        for candidate in candidates:
            try:
                self._load_candidate_pipeline(
                    candidate=candidate,
                    use_cuda=use_cuda,
                    torch_module=torch,
                    auto_model_cls=AutoModelForSequenceClassification,
                    auto_tokenizer_cls=AutoTokenizer,
                    pipeline_factory=pipeline,
                )
                return
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Failed to load business classifier model '%s' on %s: %s",
                    candidate,
                    "cuda" if use_cuda else "cpu",
                    exc,
                )
                if use_cuda and not self.config.force_cuda:
                    try:
                        self._load_candidate_pipeline(
                            candidate=candidate,
                            use_cuda=False,
                            torch_module=torch,
                            auto_model_cls=AutoModelForSequenceClassification,
                            auto_tokenizer_cls=AutoTokenizer,
                            pipeline_factory=pipeline,
                        )
                        LOGGER.warning(
                            "Loaded business classifier model '%s' on CPU after CUDA load failure.",
                            candidate,
                        )
                        return
                    except Exception as cpu_exc:
                        last_error = cpu_exc
                        LOGGER.warning(
                            "Failed to load business classifier model '%s' on CPU fallback: %s",
                            candidate,
                            cpu_exc,
                        )

        if last_error is not None:
            raise last_error
        raise RuntimeError("No candidate model configured for business classifier.")

    def _load_candidate_pipeline(
        self,
        *,
        candidate: str,
        use_cuda: bool,
        torch_module: Any,
        auto_model_cls: Any,
        auto_tokenizer_cls: Any,
        pipeline_factory: Any,
    ) -> None:
        tokenizer = load_tokenizer_with_mistral_regex_fix(
            candidate,
            auto_tokenizer_cls=auto_tokenizer_cls,
            local_files_only=self.config.local_files_only,
        )
        model = auto_model_cls.from_pretrained(
            candidate,
            local_files_only=self.config.local_files_only,
        )
        # Local checkpoints may materialize half-precision weights on CUDA. Normalize
        # to float32 so inference does not mix fp16 model weights with fp32 activations.
        model = model.to(dtype=torch_module.float32)
        model.eval()
        device_index = 0 if use_cuda else -1

        self._tokenizer = tokenizer
        self._pipeline = pipeline_factory(
            task="zero-shot-classification",
            model=model,
            tokenizer=tokenizer,
            device=device_index,
        )
        self._loaded_device = "cuda" if use_cuda else "cpu"
        self._loaded_model_name = candidate

    def _reload_current_model_on_cpu(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "transformers and torch are required for zero-shot classification."
            ) from exc

        self._pipeline = None
        self._tokenizer = None
        self._load_candidate_pipeline(
            candidate=self._loaded_model_name or self.config.model_name,
            use_cuda=False,
            torch_module=torch,
            auto_model_cls=AutoModelForSequenceClassification,
            auto_tokenizer_cls=AutoTokenizer,
            pipeline_factory=pipeline,
        )

    def _run_pipeline(self, truncated: str) -> Dict[str, Any]:
        assert self._pipeline is not None
        result = self._pipeline(
            sequences=truncated,
            candidate_labels=list(self.config.candidate_labels),
            multi_label=True,
            hypothesis_template=self.config.hypothesis_template,
            truncation=True,
            max_length=self.config.max_tokens,
        )
        return dict(result)

    def _require_loaded(self) -> None:
        if self._pipeline is None or self._tokenizer is None:
            self.load()

    def _truncate_text(self, masked_text: str) -> str:
        self._require_loaded()
        assert self._tokenizer is not None
        encoded = self._tokenizer(
            masked_text or "",
            truncation=True,
            max_length=self.config.max_tokens,
            return_attention_mask=False,
            add_special_tokens=True,
        )
        token_ids = encoded["input_ids"]
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def predict_label_probabilities(self, masked_text: str) -> Dict[str, float]:
        """Return probability for each configured label."""
        self._require_loaded()
        truncated = self._truncate_text(masked_text)
        try:
            result = self._run_pipeline(truncated)
        except RuntimeError as exc:
            if self._loaded_device != "cuda" or not _is_retryable_model_runtime_error(exc) or self.config.force_cuda:
                raise
            LOGGER.warning(
                "Retrying business classifier inference on CPU after CUDA runtime failure: %s",
                exc,
            )
            self._reload_current_model_on_cpu()
            result = self._run_pipeline(truncated)

        labels = result.get("labels", [])
        scores = result.get("scores", [])

        ordered: MutableMapping[str, float] = {
            label: 0.0 for label in self.config.candidate_labels
        }
        for label, score in zip(labels, scores):
            ordered[str(label)] = _clamp01(float(score))
        return dict(ordered)

    def analyze_text(
        self,
        masked_text: str,
        pii_score: float,
        thresholds: Mapping[str, Any] | None = None,
    ) -> Dict[str, object]:
        """Analyze masked text using business-sensitivity risk only."""
        pii = _clamp01(pii_score)
        label_probabilities = self.predict_label_probabilities(masked_text)
        top_label = max(
            label_probabilities.items(),
            key=lambda item: item[1],
        )[0]

        biz_candidates = [
            prob
            for label, prob in label_probabilities.items()
            if label != self.config.safe_label
        ]
        biz_prob = max(biz_candidates, default=0.0)

        # Final risk is based on business sensitivity probability.
        risk_value = 100.0 * biz_prob
        risk_score = int(round(_clamp100(risk_value)))
        action = _action_from_risk_score(risk_score, thresholds)

        return {
            "risk_score": risk_score,
            "action": action,
            "pii_score": pii,
            "business_probability": biz_prob,
            "aggregation_method": "business_only",
            "top_label": top_label,
            "label_probabilities": label_probabilities,
        }


class SafeFallbackBusinessClassifier(BusinessSensitiveClassifier):
    """Fallback classifier used when model loading is unavailable."""

    def load(self) -> None:
        self._loaded_device = "cpu"

    def predict_label_probabilities(self, masked_text: str) -> Dict[str, float]:
        _ = masked_text
        return {
            label: (1.0 if label == self.config.safe_label else 0.0)
            for label in self.config.candidate_labels
        }


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CLASSIFIER: BusinessSensitiveClassifier | None = None


def get_default_classifier() -> BusinessSensitiveClassifier:
    """Lazily initialize the default DeBERTa zero-shot classifier."""
    global _DEFAULT_CLASSIFIER
    with _DEFAULT_LOCK:
        if _DEFAULT_CLASSIFIER is not None:
            return _DEFAULT_CLASSIFIER

        classifier = BusinessSensitiveClassifier()
        try:
            classifier.load()
            LOGGER.info(
                "Loaded business classifier model=%s device=%s",
                classifier.config.model_name,
                classifier.loaded_device,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.warning(
                "Failed to load business classifier (%s). Falling back to safe-only mode.",
                exc,
            )
            classifier = SafeFallbackBusinessClassifier()
            classifier.load()

        _DEFAULT_CLASSIFIER = classifier
        return _DEFAULT_CLASSIFIER


def build_local_classifier(
    model_dir: str | Path,
    *,
    force_cuda: bool = False,
) -> BusinessSensitiveClassifier:
    """Build a classifier from a local model directory with no network usage."""
    model_path = Path(model_dir).resolve()
    if not model_path.exists() or not model_path.is_dir():
        raise FileNotFoundError(f"Local classifier model directory not found: {model_path}")

    classifier = BusinessSensitiveClassifier(
        config=BusinessClassifierConfig(
            model_name=str(model_path),
            fallback_model_names=(),
            local_files_only=True,
            force_cuda=force_cuda,
        )
    )
    classifier.load()
    return classifier


def analyze_text(
    masked_text: str,
    pii_score: float,
    thresholds: Mapping[str, Any] | None = None,
) -> Dict[str, object]:
    """Analyze masked text using default classifier instance."""
    return get_default_classifier().analyze_text(
        masked_text=masked_text,
        pii_score=pii_score,
        thresholds=thresholds,
    )


def risk_action_for_score(risk_score: int, thresholds: Mapping[str, Any] | None = None) -> str:
    """Expose action mapping for tests and reuse."""
    return _action_from_risk_score(risk_score, thresholds)


def compute_business_probability(
    label_probabilities: Mapping[str, float],
    *,
    safe_label: str = SAFE_LABEL,
) -> float:
    """Return max probability among all labels except safe."""
    return max(
        (_clamp01(prob) for label, prob in label_probabilities.items() if label != safe_label),
        default=0.0,
    )


def estimate_pii_score(entity_scores: Sequence[float | None], pii_total: int) -> float:
    """
    Estimate pii_score in [0,1].

    If GLiNER confidences are available, aggregate them as:
    1 - product(1 - score_i).
    Otherwise, use a lightweight count-based fallback.
    """
    scores = [_clamp01(float(score)) for score in entity_scores if score is not None]
    if scores:
        no_pii_prob = 1.0
        for score in scores:
            no_pii_prob *= (1.0 - score)
        return _clamp01(1.0 - no_pii_prob)

    if pii_total <= 0:
        return 0.0
    return _clamp01(float(pii_total) / 10.0)
