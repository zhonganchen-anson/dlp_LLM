from __future__ import annotations

import pytest

from src.risk.prompt_injection_classifier import (
    PromptInjectionClassifier,
    PromptInjectionConfig,
)


def test_prompt_injection_classifier_retries_on_cpu_after_dtype_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classifier = PromptInjectionClassifier(PromptInjectionConfig())
    classifier._loaded_device = "cuda"

    class _FailingPipeline:
        def __call__(self, *_args: object, **_kwargs: object) -> list[dict[str, object]]:
            raise RuntimeError("mat1 and mat2 must have the same dtype, but got Half and Float")

    reloaded = {"called": False}

    def _reload_current_model_on_cpu() -> None:
        reloaded["called"] = True
        classifier._loaded_device = "cpu"
        classifier._pipeline = lambda *_args, **_kwargs: [  # type: ignore[assignment]
            {"label": "SAFE", "score": 0.88}
        ]

    classifier._pipeline = _FailingPipeline()
    monkeypatch.setattr(classifier, "_reload_current_model_on_cpu", _reload_current_model_on_cpu)

    out = classifier.predict_label_probabilities("masked body")

    assert reloaded["called"] is True
    assert out["SAFE"] == pytest.approx(0.88)
