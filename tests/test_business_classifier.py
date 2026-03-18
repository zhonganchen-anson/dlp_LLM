from __future__ import annotations

import pytest

from src.risk.business_classifier import (
    BusinessClassifierConfig,
    BusinessSensitiveClassifier,
    compute_business_probability,
    estimate_pii_score,
    risk_action_for_score,
)


class StubClassifier(BusinessSensitiveClassifier):
    def __init__(self, label_probabilities: dict[str, float]):
        super().__init__(BusinessClassifierConfig())
        self._label_probabilities = dict(label_probabilities)

    def predict_label_probabilities(self, masked_text: str) -> dict[str, float]:
        _ = masked_text
        return dict(self._label_probabilities)


def test_analyze_text_uses_business_probability_and_thresholds() -> None:
    classifier = StubClassifier(
        {
            "legal confidential": 0.80,
            "financial sensitive": 0.20,
            "internal strategy": 0.10,
            "trade secret": 0.05,
            "customer list / pricing": 0.30,
            "safe": 0.40,
        }
    )

    out = classifier.analyze_text(masked_text="masked body", pii_score=0.70)

    assert out["business_probability"] == pytest.approx(0.80)
    assert out["top_label"] == "legal confidential"
    assert out["risk_score"] == 80
    assert out["action"] == "BLOCK"
    assert out["pii_score"] == pytest.approx(0.70)
    assert out["aggregation_method"] == "business_only"


def test_analyze_text_clamps_pii_score_to_unit_interval() -> None:
    classifier = StubClassifier(
        {
            "legal confidential": 0.0,
            "financial sensitive": 0.0,
            "internal strategy": 0.0,
            "trade secret": 0.0,
            "customer list / pricing": 0.0,
            "safe": 1.0,
        }
    )
    out = classifier.analyze_text(masked_text="masked body", pii_score=3.2)
    assert out["pii_score"] == 1.0
    assert out["risk_score"] == 0
    assert out["action"] == "ALLOW"


def test_compute_business_probability_excludes_safe_label() -> None:
    biz_prob = compute_business_probability(
        {
            "legal confidential": 0.45,
            "financial sensitive": 0.11,
            "internal strategy": 0.16,
            "trade secret": 0.40,
            "customer list / pricing": 0.22,
            "safe": 0.99,
        }
    )
    assert biz_prob == pytest.approx(0.45)


def test_estimate_pii_score_uses_confidence_aggregation_then_count_fallback() -> None:
    assert estimate_pii_score([0.5, 0.2, None], pii_total=3) == pytest.approx(0.6)
    assert estimate_pii_score([], pii_total=3) == pytest.approx(0.3)
    assert estimate_pii_score([], pii_total=0) == pytest.approx(0.0)


def test_risk_action_thresholds() -> None:
    assert risk_action_for_score(80) == "BLOCK"
    assert risk_action_for_score(79) == "REVIEW"
    assert risk_action_for_score(60) == "REVIEW"
    assert risk_action_for_score(59) == "WARN"
    assert risk_action_for_score(40) == "WARN"
    assert risk_action_for_score(39) == "ALLOW"


def test_risk_action_thresholds_can_be_overridden() -> None:
    thresholds = {"warn": 20, "review": 40, "block": 70}
    assert risk_action_for_score(70, thresholds) == "BLOCK"
    assert risk_action_for_score(69, thresholds) == "REVIEW"
    assert risk_action_for_score(39, thresholds) == "WARN"
    assert risk_action_for_score(19, thresholds) == "ALLOW"


def test_business_classifier_retries_on_cpu_after_dtype_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classifier = BusinessSensitiveClassifier(BusinessClassifierConfig())
    classifier._tokenizer = object()
    classifier._loaded_device = "cuda"

    class _FailingPipeline:
        def __call__(self, **_kwargs: object) -> dict[str, object]:
            raise RuntimeError("mat1 and mat2 must have the same dtype, but got Half and Float")

    reloaded = {"called": False}

    def _reload_current_model_on_cpu() -> None:
        reloaded["called"] = True
        classifier._loaded_device = "cpu"
        classifier._pipeline = lambda **_kwargs: {  # type: ignore[assignment]
            "labels": ["safe"],
            "scores": [0.91],
        }

    classifier._pipeline = _FailingPipeline()
    monkeypatch.setattr(classifier, "_truncate_text", lambda text: text)
    monkeypatch.setattr(classifier, "_reload_current_model_on_cpu", _reload_current_model_on_cpu)

    out = classifier.predict_label_probabilities("masked body")

    assert reloaded["called"] is True
    assert out["safe"] == pytest.approx(0.91)
