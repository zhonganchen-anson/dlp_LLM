import base64
from pathlib import Path
from typing import Any, Dict, List

import pytest

import backend.pipeline.masked_llm_flow as masked_flow_module
from backend.pipeline.masked_llm_flow import MaskedLLMFlow
from backend.privacy.mask_unmask import unmask_text


@pytest.fixture(autouse=True)
def _stub_classifiers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLP_ABSOLUTE_OFFLINE", "false")
    monkeypatch.setenv("DLP_RISK_BLOCK_THRESHOLD", "101")

    class _StubBusinessClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(masked_text: str, pii_score: float) -> Dict[str, Any]:
            _ = masked_text
            business_probability = 0.25
            risk_score = int(round(100 * business_probability))
            action = "ALLOW"
            if risk_score >= 80:
                action = "BLOCK"
            elif risk_score >= 60:
                action = "REVIEW"
            elif risk_score >= 40:
                action = "WARN"
            return {
                "risk_score": risk_score,
                "action": action,
                "pii_score": max(0.0, min(1.0, pii_score)),
                "business_probability": business_probability,
                "aggregation_method": "business_only",
                "top_label": "safe",
                "label_probabilities": {
                    "legal confidential": 0.05,
                    "financial sensitive": 0.1,
                    "internal strategy": 0.05,
                    "trade secret": 0.05,
                    "customer list / pricing": 0.1,
                    "safe": 0.75,
                },
            }

    class _StubPromptInjectionClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(masked_text: str) -> Dict[str, Any]:
            _ = masked_text
            return {
                "prompt_attack_probability": 0.0,
                "prompt_attack_label": "SAFE",
                "prompt_attack_label_probabilities": {"SAFE": 1.0},
            }

    monkeypatch.setattr(masked_flow_module, "_load_business_classifier", lambda *_args, **_kwargs: _StubBusinessClassifier())
    monkeypatch.setattr(
        masked_flow_module,
        "_load_prompt_injection_classifier",
        lambda *_args, **_kwargs: _StubPromptInjectionClassifier(),
    )


class DummyOpenRouterClient:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, Dict[str, Any]]:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
            }
        )
        user_message = messages[1]["content"]
        return f"Echo: {user_message}", {"total_tokens": 12}


class DummyGoogleAIStudioClient:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, Dict[str, Any]]:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
            }
        )
        user_message = messages[1]["content"]
        return f"Google Echo: {user_message}", {"total_tokens": 21}


def test_unmask_prefers_longest_placeholder_first() -> None:
    masked_text = "A <NAME_10> and <NAME_1>"
    mask_map = {"<NAME_1>": "Alpha", "<NAME_10>": "Beta"}
    assert unmask_text(masked_text, mask_map) == "A Beta and Alpha"


def test_flow_sends_masked_prompt_only_and_unmasks_locally(tmp_path: Path) -> None:
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Contact jane.doe@example.com for updates.",
        attachments=[],
        session_id="session-1",
    )
    assert inspect_out["pii_found"] is True
    assert "jane.doe@example.com" not in inspect_out["masked_text"]
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.risk_score = 10.0
    record.classification["action"] = "ALLOW"
    record.classification["decision"] = "ALLOW"
    record.classification["prompt_attack_probability"] = 0.0

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy.calls) == 1

    sent_user_content = dummy.calls[0]["messages"][1]["content"]
    assert "jane.doe@example.com" not in sent_user_content
    assert "<EMAIL_1>" in sent_user_content
    assert "jane.doe@example.com" in chat_out["final_response"]


def test_flow_includes_masked_attachment_text_for_llm(tmp_path: Path) -> None:
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    attachment_text = "Attachment contact: alex.rivera@example.com. Routing number 021000021."
    attachment_b64 = base64.b64encode(attachment_text.encode("utf-8")).decode("ascii")

    inspect_out = flow.inspect(
        prompt_text="Review the attached note.",
        attachments=[{"name": "notes.txt", "content_base64": attachment_b64}],
        session_id="session-2",
    )
    assert "[ATTACHMENTS_MASKED]" in inspect_out["masked_text"]
    assert "alex.rivera@example.com" not in inspect_out["masked_text"]
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.risk_score = 10.0
    record.classification["action"] = "ALLOW"
    record.classification["decision"] = "ALLOW"
    record.classification["prompt_attack_probability"] = 0.0

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy.calls) == 1

    sent_user_content = dummy.calls[0]["messages"][1]["content"]
    assert "[ATTACHMENTS_MASKED]" in sent_user_content
    assert "alex.rivera@example.com" not in sent_user_content
    assert "alex.rivera@example.com" in chat_out["final_response"]


def test_flow_routes_google_models_to_google_client(tmp_path: Path) -> None:
    openrouter_dummy = DummyOpenRouterClient()
    google_dummy = DummyGoogleAIStudioClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=openrouter_dummy,  # type: ignore[arg-type]
        google_ai_studio_client=google_dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Please summarize this masked text.",
        attachments=[],
        session_id="session-3",
    )
    chat_out = flow.chat(
        message_id=inspect_out["message_id"],
        unmask_output=False,
        model="google/gemini-1.5-flash",
    )

    assert len(google_dummy.calls) == 1
    assert len(openrouter_dummy.calls) == 0
    assert chat_out["provider"] == "google_ai_studio"


def test_flow_blocks_chat_when_prompt_attack_probability_exceeds_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("DLP_PROMPT_ATTACK_BLOCK_THRESHOLD", "0.60")
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Please process this text.",
        attachments=[],
        session_id="session-4",
    )
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.classification["prompt_attack_probability"] = 0.95

    with caplog.at_level("WARNING"):
        chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)

    assert len(dummy.calls) == 0
    assert chat_out["blocked"] is True
    assert chat_out["provider"] == "blocked_by_guardrail"
    assert "No upstream LLM call was made." in chat_out["warning"]
    assert any("Blocked outbound LLM call" in entry.message for entry in caplog.records)


def test_flow_blocks_chat_when_prompt_attack_probability_equals_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DLP_PROMPT_ATTACK_BLOCK_THRESHOLD", "0.80")
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Please process this text.",
        attachments=[],
        session_id="session-5",
    )
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.classification["prompt_attack_probability"] = 0.80

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=False)
    assert len(dummy.calls) == 0
    assert chat_out["blocked"] is True
    assert chat_out["provider"] == "blocked_by_guardrail"


def test_flow_blocks_chat_when_outbound_llm_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DLP_BLOCK_OUTBOUND_LLM", "true")
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Please process this text.",
        attachments=[],
        session_id="session-offline",
    )

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy.calls) == 0
    assert chat_out["blocked"] is True
    assert chat_out["provider"] == "blocked_outbound_policy"
    assert "outbound llm calls are disabled" in chat_out["warning"].lower()


def test_flow_blocks_chat_when_risk_score_is_block(tmp_path: Path) -> None:
    dummy = DummyOpenRouterClient()
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        openrouter_client=dummy,  # type: ignore[arg-type]
        ttl_seconds=120,
    )

    inspect_out = flow.inspect(
        prompt_text="Please process this text.",
        attachments=[],
        session_id="session-risk",
    )
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.risk_score = 100.0
    record.classification["action"] = "BLOCK"
    record.classification["decision"] = "BLOCK"
    record.classification["prompt_attack_probability"] = 0.0

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy.calls) == 0
    assert chat_out["blocked"] is True
    assert chat_out["provider"] == "blocked_by_risk"
    assert "risk_score=100.0" in chat_out["warning"]
