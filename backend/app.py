"""FastAPI app for secure masked LLM chat."""

from __future__ import annotations

import logging
import os
import secrets
from time import perf_counter
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from backend.admin.auth import AdminAuthStore, normalize_admin_email
from backend.llm.google_ai_studio_client import GOOGLE_DEFAULT_MODEL, GoogleAIStudioError
from backend.llm.openrouter_client import DEFAULT_MODEL, OpenRouterError
from backend.pipeline.masked_llm_flow import MaskedLLMFlow


load_dotenv()

LOGGER = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "false") -> bool:
    return (os.getenv(name, default) or "").strip().lower() in {"1", "true", "yes", "on"}


def _cors_allow_origins() -> List[str]:
    raw = (os.getenv("DLP_CORS_ALLOW_ORIGINS", "") or "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


SESSION_SECRET = (os.getenv("DLP_ADMIN_SESSION_SECRET", "") or "").strip() or secrets.token_urlsafe(32)
if not (os.getenv("DLP_ADMIN_SESSION_SECRET", "") or "").strip():
    LOGGER.warning("DLP_ADMIN_SESSION_SECRET is not set. Using an ephemeral admin session secret for this process.")


app = FastAPI(title="PII Prompt Inspector API", version="2.0.0")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="dlp_admin_session",
    same_site="lax",
    https_only=False,
    max_age=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allow_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_FLOW: MaskedLLMFlow | None = None


def get_flow() -> MaskedLLMFlow:
    global _FLOW
    if _FLOW is None:
        _FLOW = MaskedLLMFlow(ttl_seconds=int(os.getenv("DLP_MESSAGE_TTL_SECONDS", "1800")))
    return _FLOW


def _should_preload_flow_on_startup() -> bool:
    return _env_flag("DLP_PRELOAD_FLOW_ON_STARTUP", "true")


@app.on_event("startup")
def preload_flow_on_startup() -> None:
    global _FLOW
    if not _should_preload_flow_on_startup():
        LOGGER.info("Skipping MaskedLLMFlow preload because DLP_PRELOAD_FLOW_ON_STARTUP is disabled.")
        return
    if _FLOW is not None:
        LOGGER.info("MaskedLLMFlow already initialized before startup preload.")
        return

    LOGGER.info("Preloading MaskedLLMFlow on startup.")
    started_at = perf_counter()
    get_flow()
    LOGGER.info("MaskedLLMFlow startup preload completed in %.2fs.", perf_counter() - started_at)


def _admin_auth_store() -> AdminAuthStore:
    return AdminAuthStore()


def _current_admin_session(request: Request) -> Dict[str, Any]:
    raw_email = request.session.get("admin_email")
    if not isinstance(raw_email, str) or not raw_email.strip():
        return {"authenticated": False, "email": None}
    email = normalize_admin_email(raw_email)
    if not email:
        request.session.clear()
        return {"authenticated": False, "email": None}
    try:
        is_active = _admin_auth_store().is_active_email(email)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Admin auth configuration failed: {exc}") from exc
    if not is_active:
        request.session.clear()
        return {"authenticated": False, "email": None}
    return {"authenticated": True, "email": email}


def require_admin_session(request: Request) -> str:
    session = _current_admin_session(request)
    if not session["authenticated"] or not session["email"]:
        raise HTTPException(status_code=401, detail="Admin authentication required.")
    return str(session["email"])


class AttachmentPayload(BaseModel):
    name: str = Field(default="attachment.bin")
    mime_type: Optional[str] = Field(default=None)
    size: Optional[int] = Field(default=None)
    content_base64: Optional[str] = Field(default=None)
    text: Optional[str] = Field(default=None)


class InspectRequest(BaseModel):
    text: str = Field(default="")
    attachments: List[AttachmentPayload] = Field(default_factory=list)
    conversation_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)


class ChatRequest(BaseModel):
    message_id: str
    unmask_output: bool = Field(default=False)
    model: str = Field(default=DEFAULT_MODEL)
    temperature: float = Field(default=0.2)
    max_tokens: int = Field(default=800)


class ChatDirectRequest(BaseModel):
    text: str = Field(default="")
    attachments: List[AttachmentPayload] = Field(default_factory=list)
    unmask_output: bool = Field(default=False)
    conversation_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)
    model: str = Field(default=DEFAULT_MODEL)
    temperature: float = Field(default=0.2)
    max_tokens: int = Field(default=800)


class ChatHistorySettingsUpdateRequest(BaseModel):
    chat_retention_hours: int = Field(default=24, ge=1, le=24 * 365)


class AdminLoginRequest(BaseModel):
    email: str = Field(default="")
    password: str = Field(default="")


class RiskThresholdsPayload(BaseModel):
    warn: int = Field(..., ge=0, le=100)
    review: int = Field(..., ge=0, le=100)
    block: int = Field(..., ge=0, le=100)


class AdminSettingsUpdateRequest(BaseModel):
    chat_retention_hours: int = Field(default=24, ge=1, le=24 * 365)
    enabled_pii_labels: List[str] = Field(default_factory=list)
    prompt_injection_label_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    prompt_attack_block_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    business_thresholds: RiskThresholdsPayload
    combined_thresholds: RiskThresholdsPayload
    outbound_llm_enabled: bool = Field(default=True)


def _model_to_dict(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)  # type: ignore[attr-defined]
    return model.dict(exclude_none=True)  # type: ignore[no-any-return]


@app.get("/api/health")
def health() -> Dict[str, Any]:
    flow = get_flow()
    settings = flow.current_admin_settings()
    openrouter_key_present = bool((os.getenv("OPENROUTER_API_KEY", "") or "").strip())
    google_key_present = bool((os.getenv("GOOGLE_AI_STUDIO_API_KEY", "") or "").strip())
    absolute_offline_mode = _env_flag("DLP_ABSOLUTE_OFFLINE", "true")
    return {
        "ok": True,
        "openrouter_key_present": openrouter_key_present,
        "google_ai_studio_key_present": google_key_present,
        "absolute_offline_mode": absolute_offline_mode,
        "outbound_llm_blocked": not bool(settings["outbound_llm_enabled"]),
        "risk_block_threshold": int(settings["combined_thresholds"]["block"]),
        "prompt_attack_block_threshold": float(settings["prompt_attack_block_threshold"]),
        "prompt_injection_label_threshold": float(settings["prompt_injection_label_threshold"]),
        "business_thresholds": settings["business_thresholds"],
        "combined_thresholds": settings["combined_thresholds"],
        "enabled_pii_labels": settings["enabled_pii_labels"],
        "force_cuda_configured": _env_flag("DLP_FORCE_CUDA", "false"),
        "default_models": {
            "openrouter": DEFAULT_MODEL,
            "google_ai_studio": GOOGLE_DEFAULT_MODEL,
        },
    }


@app.get("/api/runtime")
def runtime_status() -> Dict[str, Any]:
    try:
        return get_flow().runtime_status()
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Runtime status failed: {exc}") from exc


@app.get("/api/admin/session")
def admin_session(request: Request) -> Dict[str, Any]:
    return _current_admin_session(request)


@app.post("/api/admin/login")
def admin_login(request: Request, payload: AdminLoginRequest) -> Dict[str, Any]:
    try:
        user = _admin_auth_store().authenticate(payload.email, payload.password)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Admin auth configuration failed: {exc}") from exc
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid admin email or password.")
    request.session.clear()
    request.session["admin_email"] = user.email
    return {
        "authenticated": True,
        "email": user.email,
    }


@app.post("/api/admin/logout")
def admin_logout(request: Request) -> Dict[str, Any]:
    request.session.clear()
    return {
        "authenticated": False,
        "email": None,
    }


@app.get("/api/admin/settings")
def get_admin_settings(admin_email: str = Depends(require_admin_session)) -> Dict[str, Any]:
    try:
        return get_flow().get_admin_settings(session_email=admin_email)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Admin settings failed: {exc}") from exc


@app.put("/api/admin/settings")
def update_admin_settings(
    request: AdminSettingsUpdateRequest,
    admin_email: str = Depends(require_admin_session),
) -> Dict[str, Any]:
    try:
        return get_flow().update_admin_settings(
            session_email=admin_email,
            settings=_model_to_dict(request),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Admin settings update failed: {exc}") from exc


@app.get("/api/admin/audit-events")
def get_admin_audit_events(
    event_type: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    admin_email: str = Depends(require_admin_session),
) -> Dict[str, Any]:
    try:
        _ = admin_email
        return get_flow().list_admin_audit_events(event_type=event_type, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Admin audit log failed: {exc}") from exc


@app.post("/api/inspect")
def inspect(request: InspectRequest) -> Dict[str, Any]:
    try:
        attachments = [_model_to_dict(item) for item in request.attachments]
        return get_flow().inspect(
            prompt_text=request.text,
            attachments=attachments,
            conversation_id=request.conversation_id,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Inspect failed: {exc}") from exc


@app.post("/api/chat")
def chat(request: ChatRequest) -> Dict[str, Any]:
    try:
        return get_flow().chat(
            message_id=request.message_id,
            unmask_output=request.unmask_output,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OpenRouterError, GoogleAIStudioError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc


@app.get("/api/conversations")
def list_conversations() -> Dict[str, Any]:
    try:
        return {"conversations": get_flow().list_conversations()}
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Conversation list failed: {exc}") from exc


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> Dict[str, Any]:
    try:
        return get_flow().get_conversation(conversation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Conversation load failed: {exc}") from exc


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> Dict[str, Any]:
    try:
        return get_flow().delete_conversation(conversation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Conversation delete failed: {exc}") from exc


@app.get("/api/settings/chat-history")
def get_chat_history_settings(admin_email: str = Depends(require_admin_session)) -> Dict[str, Any]:
    try:
        _ = admin_email
        return get_flow().get_conversation_settings()
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Chat history settings failed: {exc}") from exc


@app.put("/api/settings/chat-history")
def update_chat_history_settings(
    request: ChatHistorySettingsUpdateRequest,
    admin_email: str = Depends(require_admin_session),
) -> Dict[str, Any]:
    try:
        _ = admin_email
        return get_flow().update_conversation_settings(
            chat_retention_hours=request.chat_retention_hours,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Chat history settings update failed: {exc}") from exc


@app.post("/api/chat_direct")
def chat_direct(request: ChatDirectRequest) -> Dict[str, Any]:
    try:
        attachments = [_model_to_dict(item) for item in request.attachments]
        return get_flow().run_masked_llm(
            prompt_text=request.text,
            attachments=attachments,
            unmask_output=request.unmask_output,
            conversation_id=request.conversation_id,
            session_id=request.session_id,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OpenRouterError, GoogleAIStudioError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"chat_direct failed: {exc}") from exc
