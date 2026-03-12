"""FastAPI app for secure masked LLM chat."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.llm.google_ai_studio_client import GOOGLE_DEFAULT_MODEL, GoogleAIStudioError
from backend.llm.openrouter_client import DEFAULT_MODEL, OpenRouterError
from backend.pipeline.masked_llm_flow import MaskedLLMFlow


load_dotenv()

app = FastAPI(title="PII Prompt Inspector API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

flow = MaskedLLMFlow(ttl_seconds=int(os.getenv("DLP_MESSAGE_TTL_SECONDS", "1800")))


class AttachmentPayload(BaseModel):
    name: str = Field(default="attachment.bin")
    mime_type: Optional[str] = Field(default=None)
    size: Optional[int] = Field(default=None)
    content_base64: Optional[str] = Field(default=None)
    text: Optional[str] = Field(default=None)


class InspectRequest(BaseModel):
    text: str = Field(default="")
    attachments: List[AttachmentPayload] = Field(default_factory=list)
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
    session_id: Optional[str] = Field(default=None)
    model: str = Field(default=DEFAULT_MODEL)
    temperature: float = Field(default=0.2)
    max_tokens: int = Field(default=800)


def _model_to_dict(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)  # type: ignore[attr-defined]
    return model.dict(exclude_none=True)  # type: ignore[no-any-return]


@app.get("/api/health")
def health() -> Dict[str, Any]:
    openrouter_key_present = bool((os.getenv("OPENROUTER_API_KEY", "") or "").strip())
    google_key_present = bool((os.getenv("GOOGLE_AI_STUDIO_API_KEY", "") or "").strip())
    absolute_offline_mode = (os.getenv("DLP_ABSOLUTE_OFFLINE", "true") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    outbound_llm_blocked = (os.getenv("DLP_BLOCK_OUTBOUND_LLM", "false") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    risk_block_threshold = float(os.getenv("DLP_RISK_BLOCK_THRESHOLD", "80"))
    prompt_attack_block_threshold = float(os.getenv("DLP_PROMPT_ATTACK_BLOCK_THRESHOLD", "0.80"))
    return {
        "ok": True,
        "openrouter_key_present": openrouter_key_present,
        "google_ai_studio_key_present": google_key_present,
        "absolute_offline_mode": absolute_offline_mode,
        "outbound_llm_blocked": outbound_llm_blocked,
        "risk_block_threshold": risk_block_threshold,
        "prompt_attack_block_threshold": prompt_attack_block_threshold,
        "default_models": {
            "openrouter": DEFAULT_MODEL,
            "google_ai_studio": GOOGLE_DEFAULT_MODEL,
        },
    }


@app.post("/api/inspect")
def inspect(request: InspectRequest) -> Dict[str, Any]:
    try:
        attachments = [_model_to_dict(item) for item in request.attachments]
        return flow.inspect(
            prompt_text=request.text,
            attachments=attachments,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=500, detail=f"Inspect failed: {exc}") from exc


@app.post("/api/chat")
def chat(request: ChatRequest) -> Dict[str, Any]:
    try:
        return flow.chat(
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


@app.post("/api/chat_direct")
def chat_direct(request: ChatDirectRequest) -> Dict[str, Any]:
    try:
        attachments = [_model_to_dict(item) for item in request.attachments]
        return flow.run_masked_llm(
            prompt_text=request.text,
            attachments=attachments,
            unmask_output=request.unmask_output,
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
