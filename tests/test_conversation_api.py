import time
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import backend.app as app_module
import backend.pipeline.masked_llm_flow as masked_flow_module
from backend.admin.auth import hash_password
from backend.pipeline.masked_llm_flow import MaskedLLMFlow
from backend.storage.conversation_store import ConversationStore
from backend.storage.session_store import SessionStore
from src.risk.business_classifier import risk_action_for_score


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


def _write_admin_auth_file(path: Path, *, active: bool = True) -> None:
    path.write_text(
        "\n".join(
            [
                "admins:",
                "  - email: anson.chen@datacm.com",
                f"    password_hash: {hash_password('Ysxcherie1234')}",
                f"    active: {'true' if active else 'false'}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _login_admin(client: TestClient, *, email: str = "ANSON.CHEN@DataCM.com", password: str = "Ysxcherie1234") -> Dict[str, Any]:
    response = client.post(
        "/api/admin/login",
        json={"email": email, "password": password},
    )
    assert response.status_code == 200
    return response.json()


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DLP_ABSOLUTE_OFFLINE", "false")
    monkeypatch.setenv("DLP_RISK_BLOCK_THRESHOLD", "101")
    monkeypatch.setenv("DLP_FORCE_CUDA", "false")
    monkeypatch.setenv("DLP_ADMIN_SESSION_SECRET", "test-admin-session-secret")
    auth_path = tmp_path / "admin_auth.yml"
    _write_admin_auth_file(auth_path)
    monkeypatch.setenv("DLP_ADMIN_AUTH_PATH", str(auth_path))

    class _StubBusinessClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(
            masked_text: str,
            pii_score: float,
            thresholds: Dict[str, Any] | None = None,
            ) -> Dict[str, Any]:
                _ = masked_text
                action = risk_action_for_score(20, thresholds)
                return {
                    "risk_score": 20,
                    "action": action,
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
    assert payload["admin_settings"]["combined_thresholds"]["block"] == 100


def test_preload_flow_on_startup_builds_flow_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    original_flow = app_module._FLOW
    sentinel = object()
    calls: List[str] = []

    def _fake_get_flow():
        calls.append("called")
        app_module._FLOW = sentinel  # type: ignore[assignment]
        return sentinel

    monkeypatch.delenv("DLP_PRELOAD_FLOW_ON_STARTUP", raising=False)
    monkeypatch.setattr(app_module, "get_flow", _fake_get_flow)
    app_module._FLOW = None

    try:
        app_module.preload_flow_on_startup()
        assert calls == ["called"]
        assert app_module._FLOW is sentinel
    finally:
        app_module._FLOW = original_flow


def test_preload_flow_on_startup_skips_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    original_flow = app_module._FLOW
    calls: List[str] = []

    def _fake_get_flow():
        calls.append("called")
        return object()

    monkeypatch.setenv("DLP_PRELOAD_FLOW_ON_STARTUP", "false")
    monkeypatch.setattr(app_module, "get_flow", _fake_get_flow)
    app_module._FLOW = None

    try:
        app_module.preload_flow_on_startup()
        assert calls == []
        assert app_module._FLOW is None
    finally:
        app_module._FLOW = original_flow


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
    _login_admin(api_client)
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


def test_admin_login_is_case_insensitive_for_email(api_client: TestClient) -> None:
    payload = _login_admin(api_client)
    assert payload["authenticated"] is True
    assert payload["email"] == "anson.chen@datacm.com"

    session_response = api_client.get("/api/admin/session")
    assert session_response.status_code == 200
    assert session_response.json()["authenticated"] is True


def test_admin_login_rejects_wrong_password(api_client: TestClient) -> None:
    response = api_client.post(
        "/api/admin/login",
        json={"email": "anson.chen@datacm.com", "password": "ysxcherie1234"},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid admin email or password."


def test_admin_settings_require_authentication(api_client: TestClient) -> None:
    response = api_client.get("/api/admin/settings")
    assert response.status_code == 401
    assert response.json()["detail"] == "Admin authentication required."


def test_admin_audit_events_require_authentication(api_client: TestClient) -> None:
    response = api_client.get("/api/admin/audit-events")
    assert response.status_code == 401
    assert response.json()["detail"] == "Admin authentication required."


def test_admin_logout_clears_session(api_client: TestClient) -> None:
    _login_admin(api_client)
    logout_response = api_client.post("/api/admin/logout")
    assert logout_response.status_code == 200
    assert logout_response.json()["authenticated"] is False

    session_response = api_client.get("/api/admin/session")
    assert session_response.status_code == 200
    assert session_response.json()["authenticated"] is False


def test_admin_audit_events_endpoint_returns_review_and_block_entries(api_client: TestClient) -> None:
    _login_admin(api_client)
    save_response = api_client.put(
        "/api/admin/settings",
        json={
            "chat_retention_hours": 24,
            "enabled_pii_labels": ["PERSON", "EMAIL"],
            "prompt_injection_label_threshold": 0.5,
            "prompt_attack_block_threshold": 0.8,
            "business_thresholds": {"warn": 10, "review": 15, "block": 30},
            "combined_thresholds": {"warn": 10, "review": 15, "block": 30},
            "outbound_llm_enabled": True,
        },
    )
    assert save_response.status_code == 200

    inspect_response = api_client.post("/api/inspect", json={"text": "Review this prompt", "attachments": []})
    assert inspect_response.status_code == 200
    inspected = inspect_response.json()
    assert inspected["classification"]["action"] == "REVIEW"

    assert app_module._FLOW is not None
    record = app_module._FLOW.store.get(inspected["message_id"])
    assert record is not None
    record.classification["prompt_attack_probability"] = 0.95

    blocked_response = api_client.post(
        "/api/chat",
        json={"message_id": inspected["message_id"], "unmask_output": True},
    )
    assert blocked_response.status_code == 200
    assert blocked_response.json()["blocked"] is True

    audit_response = api_client.get("/api/admin/audit-events?limit=20")
    assert audit_response.status_code == 200
    payload = audit_response.json()

    assert payload["summary"]["review_events"] >= 1
    assert payload["summary"]["block_events"] >= 1
    assert any(event["event_type"] == "REVIEW" and event["stage"] == "inspect" for event in payload["events"])
    assert any(event["event_type"] == "BLOCK" and event["stage"] == "chat" for event in payload["events"])


def test_disabled_admin_cannot_log_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLP_ABSOLUTE_OFFLINE", "false")
    monkeypatch.setenv("DLP_RISK_BLOCK_THRESHOLD", "101")
    monkeypatch.setenv("DLP_FORCE_CUDA", "false")
    monkeypatch.setenv("DLP_ADMIN_SESSION_SECRET", "test-admin-session-secret")
    auth_path = tmp_path / "admin_auth.yml"
    _write_admin_auth_file(auth_path, active=False)
    monkeypatch.setenv("DLP_ADMIN_AUTH_PATH", str(auth_path))

    class _StubBusinessClassifier:
        loaded_device = "cpu"

        @staticmethod
        def analyze_text(
            masked_text: str,
            pii_score: float,
            thresholds: Dict[str, Any] | None = None,
        ) -> Dict[str, Any]:
            _ = masked_text
            action = risk_action_for_score(20, thresholds)
            return {
                "risk_score": 20,
                "action": action,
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
        response = client.post(
            "/api/admin/login",
            json={"email": "anson.chen@datacm.com", "password": "Ysxcherie1234"},
        )
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid admin email or password."
    app_module._FLOW = None


def test_admin_settings_update_persists_and_updates_health(api_client: TestClient) -> None:
    _login_admin(api_client)
    settings_response = api_client.put(
        "/api/admin/settings",
        json={
            "chat_retention_hours": 48,
            "enabled_pii_labels": ["EMAIL", "PHONE"],
            "prompt_injection_label_threshold": 0.65,
            "prompt_attack_block_threshold": 0.72,
            "business_thresholds": {"warn": 25, "review": 50, "block": 75},
            "combined_thresholds": {"warn": 20, "review": 45, "block": 70},
            "outbound_llm_enabled": False,
        },
    )
    assert settings_response.status_code == 200
    payload = settings_response.json()
    assert payload["settings"]["chat_retention_hours"] == 48
    assert payload["settings"]["enabled_pii_labels"] == ["EMAIL", "PHONE"]
    assert payload["settings"]["combined_thresholds"]["block"] == 70

    health_response = api_client.get("/api/health")
    assert health_response.status_code == 200
    health_payload = health_response.json()
    assert health_payload["risk_block_threshold"] == 70
    assert health_payload["prompt_attack_block_threshold"] == 0.72
    assert health_payload["outbound_llm_blocked"] is True

    assert app_module._FLOW is not None
    flow = MaskedLLMFlow(
        models_dir=app_module._FLOW.models_dir,
        ttl_seconds=120,
        conversation_store=ConversationStore(app_module._FLOW.conversation_store.db_path),
        store=SessionStore(ttl_seconds=120, db_path=app_module._FLOW.store.db_path),
        chat_runner=DummyChatRunner(),  # type: ignore[arg-type]
    )
    assert flow.current_admin_settings()["combined_thresholds"]["block"] == 70
