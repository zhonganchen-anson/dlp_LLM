import base64
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pytest

import backend.pipeline.masked_llm_flow as masked_flow_module
from backend.pipeline.masked_llm_flow import MaskedLLMFlow
from backend.privacy.mask_unmask import unmask_text
from backend.storage.conversation_store import ConversationStore
from backend.storage.session_store import SessionStore
from src.risk.business_classifier import risk_action_for_score


@pytest.fixture(autouse=True)
def _stub_classifiers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLP_ABSOLUTE_OFFLINE", "false")
    monkeypatch.setenv("DLP_RISK_BLOCK_THRESHOLD", "101")
    monkeypatch.setenv("DLP_FORCE_CUDA", "false")

    class _StubBusinessClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(
            masked_text: str,
            pii_score: float,
            thresholds: Dict[str, Any] | None = None,
        ) -> Dict[str, Any]:
            _ = masked_text
            business_probability = 0.25
            risk_score = int(round(100 * business_probability))
            action = risk_action_for_score(risk_score, thresholds)
            return {
                "risk_score": risk_score,
                "action": action,
                "pii_score": max(0.0, min(1.0, pii_score)),
                "business_probability": business_probability,
                "aggregation_method": "business_only",
                "top_label": "safe",
                "label_probabilities": {"safe": 0.75},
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


class DummyChatRunner:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def invoke(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        history: List[Dict[str, str]],
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ):
        self.calls.append(
            {
                "provider": provider,
                "model": model,
                "system_prompt": system_prompt,
                "history": history,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )

        class _Result:
            def __init__(self, content: str) -> None:
                self.content = content
                self.usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}

        prefix = "Google Echo: " if provider == "google_ai_studio" else "Echo: "
        return _Result(f"{prefix}{user_prompt}")


def build_flow(tmp_path: Path, chat_runner: DummyChatRunner | None = None) -> MaskedLLMFlow:
    return MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        ttl_seconds=120,
        conversation_store=ConversationStore(tmp_path / "chat_history.db"),
        store=SessionStore(ttl_seconds=120, db_path=tmp_path / "session_state.db"),
        chat_runner=chat_runner or DummyChatRunner(),  # type: ignore[arg-type]
    )


def test_unmask_prefers_longest_placeholder_first() -> None:
    masked_text = "A <NAME_10> and <NAME_1>"
    mask_map = {"<NAME_1>": "Alpha", "<NAME_10>": "Beta"}
    assert unmask_text(masked_text, mask_map) == "A Beta and Alpha"


def test_flow_sends_masked_prompt_only_and_unmasks_locally(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    inspect_out = flow.inspect(
        prompt_text="Contact jane.doe@example.com for updates.",
        attachments=[],
        session_id="session-1",
    )
    assert inspect_out["pii_found"] is True
    assert "jane.doe@example.com" not in inspect_out["masked_text"]

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy_runner.calls) == 1
    assert "jane.doe@example.com" not in dummy_runner.calls[0]["user_prompt"]
    assert "<EMAIL_1>" in dummy_runner.calls[0]["user_prompt"]
    assert "jane.doe@example.com" in chat_out["final_response"]
    assert chat_out["conversation_id"]


def test_flow_includes_masked_attachment_text_for_llm(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    attachment_text = "Attachment contact: alex.rivera@example.com. Routing number 021000021."
    attachment_b64 = base64.b64encode(attachment_text.encode("utf-8")).decode("ascii")

    inspect_out = flow.inspect(
        prompt_text="Review the attached note.",
        attachments=[{"name": "notes.txt", "content_base64": attachment_b64}],
        session_id="session-2",
    )

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert "[ATTACHMENTS_MASKED]" in dummy_runner.calls[0]["user_prompt"]
    assert "alex.rivera@example.com" not in dummy_runner.calls[0]["user_prompt"]
    assert "alex.rivera@example.com" in chat_out["final_response"]


def test_flow_inspect_accepts_xlsx_attachment_without_tempfile_lock(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Roster"
    sheet["A1"] = "Employee"
    sheet["B1"] = "Email"
    sheet["A2"] = "Alex Rivera"
    sheet["B2"] = "alex.rivera@example.com"

    workbook_path = tmp_path / "attachment.xlsx"
    workbook.save(workbook_path)
    workbook.close()

    attachment_b64 = base64.b64encode(workbook_path.read_bytes()).decode("ascii")

    inspect_out = flow.inspect(
        prompt_text="Review the attached spreadsheet.",
        attachments=[{"name": "attachment.xlsx", "content_base64": attachment_b64}],
        session_id="session-xlsx",
    )

    assert inspect_out["model_input_metadata"]["attachments_provided"] == 1
    assert "[ATTACHMENTS_MASKED]" in inspect_out["masked_text"]
    assert "attachment.xlsx" in inspect_out["masked_text"]


def test_follow_up_turn_uses_prior_masked_history(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    first_inspect = flow.inspect(prompt_text="Email jane.doe@example.com.", attachments=[])
    first_chat = flow.chat(message_id=first_inspect["message_id"], unmask_output=True)

    second_inspect = flow.inspect(
        prompt_text="Use the prior answer and summarize it.",
        attachments=[],
        conversation_id=first_chat["conversation_id"],
    )
    flow.chat(message_id=second_inspect["message_id"], unmask_output=False)

    assert len(dummy_runner.calls) == 2
    second_history = dummy_runner.calls[1]["history"]
    assert any(item["role"] == "user" and item["content"] == first_inspect["masked_text"] for item in second_history)
    assert any(item["role"] == "assistant" and item["content"] == first_chat["masked_response"] for item in second_history)


def test_blocked_guardrail_persists_warning_without_model_call(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    inspect_out = flow.inspect(prompt_text="Please process this text.", attachments=[])
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.classification["prompt_attack_probability"] = 0.95

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert len(dummy_runner.calls) == 0
    assert chat_out["blocked"] is True
    assert chat_out["provider"] == "blocked_by_guardrail"

    conversation = flow.get_conversation(chat_out["conversation_id"])
    assert len(conversation["messages"]) == 2
    assert "No upstream LLM call was made." in conversation["messages"][1]["content"]


def test_masked_only_persistence_never_stores_raw_pii(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    db_path = tmp_path / "chat_history.db"
    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        ttl_seconds=120,
        conversation_store=ConversationStore(db_path),
        store=SessionStore(ttl_seconds=120, db_path=tmp_path / "session_state.db"),
        chat_runner=dummy_runner,  # type: ignore[arg-type]
    )

    inspect_out = flow.inspect(prompt_text="Send the result to jane.doe@example.com.", attachments=[])
    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    assert chat_out["conversation_id"]

    with sqlite3.connect(db_path) as conn:
      rows = conn.execute("SELECT content_masked FROM messages").fetchall()
    joined = " ".join(row[0] for row in rows)
    assert "jane.doe@example.com" not in joined
    assert "<EMAIL_1>" in joined


def test_legacy_session_id_is_supported(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    inspect_out = flow.inspect(
        prompt_text="Please summarize this text.",
        attachments=[],
        session_id="legacy-session",
    )
    assert inspect_out["conversation_id"] == "legacy-session"

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=False)
    assert chat_out["conversation_id"] == "legacy-session"
    conversations = flow.list_conversations()
    assert len(conversations) == 1


def test_chat_can_resume_after_flow_recreation(tmp_path: Path) -> None:
    first_runner = DummyChatRunner()
    first_flow = build_flow(tmp_path, first_runner)

    inspect_out = first_flow.inspect(
        prompt_text="Email jane.doe@example.com.",
        attachments=[],
    )

    second_runner = DummyChatRunner()
    second_flow = build_flow(tmp_path, second_runner)
    chat_out = second_flow.chat(message_id=inspect_out["message_id"], unmask_output=True)

    assert chat_out["conversation_id"]
    assert len(second_runner.calls) == 1
    assert "jane.doe@example.com" in chat_out["final_response"]


def test_flow_retention_settings_purge_expired_history(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())

    inspect_out = flow.inspect(prompt_text="Please remember this.", attachments=[])
    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=False)

    with sqlite3.connect(flow.conversation_store.db_path) as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            ("2026-03-01T00:00:00+00:00", chat_out["conversation_id"]),
        )

    updated_settings = flow.update_conversation_settings(chat_retention_hours=1)
    assert updated_settings["chat_retention_hours"] == 1
    assert updated_settings["deleted_count"] == 1
    assert updated_settings["deleted_conversation_ids"] == [chat_out["conversation_id"]]
    assert flow.list_conversations() == []


def test_admin_settings_disable_gliner_label_immediately(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())
    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": ["PHONE"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.8,
            "business_thresholds": {"warn": 40, "review": 60, "block": 80},
            "combined_thresholds": {"warn": 40, "review": 60, "block": 80},
            "outbound_llm_enabled": True,
        },
    )

    inspect_out = flow.inspect(prompt_text="Email jane.doe@example.com.", attachments=[])
    assert inspect_out["pii_found"] is False
    assert "<EMAIL_1>" not in inspect_out["masked_text"]


def test_admin_settings_disable_regex_fallback_label_immediately(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())
    flow.masker.force_regex_fallback = True
    flow.masker.backend = "regex_fallback"
    flow.masker.model = None
    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": ["PHONE"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.8,
            "business_thresholds": {"warn": 40, "review": 60, "block": 80},
            "combined_thresholds": {"warn": 40, "review": 60, "block": 80},
            "outbound_llm_enabled": True,
        },
    )

    inspect_out = flow.inspect(prompt_text="Email jane.doe@example.com.", attachments=[])
    assert inspect_out["pii_found"] is False
    assert "<EMAIL_1>" not in inspect_out["masked_text"]


def test_admin_thresholds_change_business_and_combined_actions(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())
    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": flow.current_admin_settings()["enabled_pii_labels"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.8,
            "business_thresholds": {"warn": 10, "review": 20, "block": 30},
            "combined_thresholds": {"warn": 10, "review": 20, "block": 30},
            "outbound_llm_enabled": True,
        },
    )

    inspect_out = flow.inspect(prompt_text="Please summarize this.", attachments=[])
    assert inspect_out["classification"]["business_action"] == "REVIEW"
    assert inspect_out["classification"]["action"] == "REVIEW"


def test_review_decision_records_audit_event(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())
    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": flow.current_admin_settings()["enabled_pii_labels"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.8,
            "business_thresholds": {"warn": 10, "review": 20, "block": 30},
            "combined_thresholds": {"warn": 10, "review": 20, "block": 30},
            "outbound_llm_enabled": True,
        },
    )

    inspect_out = flow.inspect(prompt_text="Please summarize this.", attachments=[])
    audit_payload = flow.list_admin_audit_events(event_type="REVIEW", limit=10)

    assert inspect_out["classification"]["action"] == "REVIEW"
    assert audit_payload["summary"]["review_events"] == 1
    assert len(audit_payload["events"]) == 1
    assert audit_payload["events"][0]["event_type"] == "REVIEW"
    assert audit_payload["events"][0]["stage"] == "inspect"
    assert audit_payload["events"][0]["reason_code"] == "combined_risk_review"
    assert audit_payload["events"][0]["message_id"] == inspect_out["message_id"]


def test_blocked_chat_records_audit_event(tmp_path: Path) -> None:
    dummy_runner = DummyChatRunner()
    flow = build_flow(tmp_path, dummy_runner)

    inspect_out = flow.inspect(prompt_text="Please process this text.", attachments=[])
    record = flow.store.get(inspect_out["message_id"])
    assert record is not None
    record.classification["prompt_attack_probability"] = 0.95

    chat_out = flow.chat(message_id=inspect_out["message_id"], unmask_output=True)
    audit_payload = flow.list_admin_audit_events(event_type="BLOCK", limit=10)

    assert len(dummy_runner.calls) == 0
    assert chat_out["blocked"] is True
    assert audit_payload["summary"]["block_events"] == 1
    assert len(audit_payload["events"]) == 1
    assert audit_payload["events"][0]["event_type"] == "BLOCK"
    assert audit_payload["events"][0]["stage"] == "chat"
    assert audit_payload["events"][0]["reason_code"] == "prompt_attack_block_enforced"
    assert audit_payload["events"][0]["conversation_id"] == chat_out["conversation_id"]


def test_prompt_injection_label_threshold_controls_prompt_injection_tag(tmp_path: Path) -> None:
    flow = build_flow(tmp_path, DummyChatRunner())

    class _HighPromptInjection:
        loaded_device = "cpu"
        loaded_model_name = "stub"

        @staticmethod
        def analyze_text(masked_text: str) -> Dict[str, Any]:
            _ = masked_text
            return {
                "prompt_attack_probability": 0.6,
                "prompt_attack_label": "ATTACK",
                "prompt_attack_label_probabilities": {"ATTACK": 0.6, "SAFE": 0.4},
            }

    flow.prompt_injection_classifier = _HighPromptInjection()
    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": flow.current_admin_settings()["enabled_pii_labels"],
            "prompt_injection_label_threshold": 0.7,
            "prompt_attack_block_threshold": 0.95,
            "business_thresholds": {"warn": 40, "review": 60, "block": 80},
            "combined_thresholds": {"warn": 40, "review": 60, "block": 80},
            "outbound_llm_enabled": True,
        },
    )
    inspect_without_label = flow.inspect(prompt_text="Please summarize this.", attachments=[])
    assert "PROMPT_INJECTION" not in inspect_without_label["labels"]

    flow.update_admin_settings(
        session_email="anson.chen@datacm.com",
        settings={
            "chat_retention_hours": 24,
            "enabled_pii_labels": flow.current_admin_settings()["enabled_pii_labels"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.95,
            "business_thresholds": {"warn": 40, "review": 60, "block": 80},
            "combined_thresholds": {"warn": 40, "review": 60, "block": 80},
            "outbound_llm_enabled": True,
        },
    )
    inspect_with_label = flow.inspect(prompt_text="Please summarize this.", attachments=[])
    assert "PROMPT_INJECTION" in inspect_with_label["labels"]
