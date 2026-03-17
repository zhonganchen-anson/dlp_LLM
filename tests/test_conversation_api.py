import time
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import backend.app as app_module
import backend.pipeline.masked_llm_flow as masked_flow_module
from backend.pipeline.masked_llm_flow import MaskedLLMFlow
from backend.storage.conversation_store import ConversationStore
from backend.storage.session_store import SessionStore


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
                "history": history,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "system_prompt": system_prompt,
            }
        )

        class _Result:
            def __init__(self, content: str) -> None:
                self.content = content
                self.usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

        return _Result(f"Echo: {user_prompt}")


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DLP_ABSOLUTE_OFFLINE", "false")
    monkeypatch.setenv("DLP_RISK_BLOCK_THRESHOLD", "101")
    monkeypatch.setenv("DLP_FORCE_CUDA", "false")

    class _StubBusinessClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(masked_text: str, pii_score: float) -> Dict[str, Any]:
            _ = masked_text
            return {
                "risk_score": 20,
                "action": "ALLOW",
                "pii_score": max(0.0, min(1.0, pii_score)),
                "business_probability": 0.2,
                "aggregation_method": "business_only",
                "top_label": "safe",
                "label_probabilities": {"safe": 1.0},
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

    flow = MaskedLLMFlow(
        models_dir=tmp_path / "missing_models",
        ttl_seconds=120,
        conversation_store=ConversationStore(tmp_path / "chat_history.db"),
        store=SessionStore(ttl_seconds=120, db_path=tmp_path / "session_state.db"),
        chat_runner=DummyChatRunner(),  # type: ignore[arg-type]
    )
    app_module._FLOW = flow
    with TestClient(app_module.app) as client:
        yield client
    app_module._FLOW = None


def test_conversation_endpoints_return_saved_thread(api_client: TestClient) -> None:
    inspect_response = api_client.post("/api/inspect", json={"text": "Email jane.doe@example.com", "attachments": []})
    assert inspect_response.status_code == 200
    inspected = inspect_response.json()

    chat_response = api_client.post(
        "/api/chat",
        json={"message_id": inspected["message_id"], "unmask_output": True},
    )
    assert chat_response.status_code == 200
    chatted = chat_response.json()

    list_response = api_client.get("/api/conversations")
    assert list_response.status_code == 200
    conversations = list_response.json()["conversations"]
    assert len(conversations) == 1
    assert conversations[0]["id"] == chatted["conversation_id"]

    detail_response = api_client.get(f"/api/conversations/{chatted['conversation_id']}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["id"] == chatted["conversation_id"]
    assert len(detail["messages"]) == 2


def test_conversation_list_orders_latest_first(api_client: TestClient) -> None:
    first_inspect = api_client.post("/api/inspect", json={"text": "First thread", "attachments": []}).json()
    first_chat = api_client.post("/api/chat", json={"message_id": first_inspect["message_id"], "unmask_output": False}).json()

    time.sleep(1.1)

    second_inspect = api_client.post("/api/inspect", json={"text": "Second thread", "attachments": []}).json()
    second_chat = api_client.post("/api/chat", json={"message_id": second_inspect["message_id"], "unmask_output": False}).json()

    list_response = api_client.get("/api/conversations")
    conversations = list_response.json()["conversations"]

    assert conversations[0]["id"] == second_chat["conversation_id"]
    assert conversations[1]["id"] == first_chat["conversation_id"]


def test_runtime_endpoint_returns_processing_devices(api_client: TestClient) -> None:
    runtime_response = api_client.get("/api/runtime")
    assert runtime_response.status_code == 200
    payload = runtime_response.json()

    assert "masker" in payload
    assert payload["business_classifier"]["device"] == "cpu"
    assert payload["prompt_injection_classifier"]["device"] == "cpu"


def test_delete_conversation_endpoint_removes_saved_thread(api_client: TestClient) -> None:
    inspect_response = api_client.post("/api/inspect", json={"text": "Delete this thread", "attachments": []})
    chatted = api_client.post(
        "/api/chat",
        json={"message_id": inspect_response.json()["message_id"], "unmask_output": False},
    ).json()

    delete_response = api_client.delete(f"/api/conversations/{chatted['conversation_id']}")
    assert delete_response.status_code == 200
    assert delete_response.json()["deleted"] is True

    list_response = api_client.get("/api/conversations")
    assert list_response.status_code == 200
    assert list_response.json()["conversations"] == []

    detail_response = api_client.get(f"/api/conversations/{chatted['conversation_id']}")
    assert detail_response.status_code == 404


def test_chat_history_settings_update_purges_expired_threads(api_client: TestClient) -> None:
    settings_response = api_client.get("/api/settings/chat-history")
    assert settings_response.status_code == 200
    assert settings_response.json()["chat_retention_hours"] == 24

    inspect_response = api_client.post("/api/inspect", json={"text": "Old thread", "attachments": []})
    chatted = api_client.post(
        "/api/chat",
        json={"message_id": inspect_response.json()["message_id"], "unmask_output": False},
    ).json()

    assert app_module._FLOW is not None
    db_path = app_module._FLOW.conversation_store.db_path
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            ("2026-03-01T00:00:00+00:00", chatted["conversation_id"]),
        )

    update_response = api_client.put("/api/settings/chat-history", json={"chat_retention_hours": 1})
    assert update_response.status_code == 200
    payload = update_response.json()
    assert payload["chat_retention_hours"] == 1
    assert payload["deleted_count"] == 1
    assert payload["deleted_conversation_ids"] == [chatted["conversation_id"]]

    list_response = api_client.get("/api/conversations")
    assert list_response.status_code == 200
    assert list_response.json()["conversations"] == []
