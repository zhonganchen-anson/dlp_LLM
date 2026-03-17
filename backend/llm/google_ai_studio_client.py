"""Google AI Studio (Gemini) chat client."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import requests


GOOGLE_DEFAULT_MODEL = "google/gemini-2.5-flash"
GOOGLE_ENDPOINT_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
GOOGLE_MODEL_ALIASES = {
    "gemini-1.5-pro": "gemini-2.5-pro",
    "gemini-1.5-flash": "gemini-2.5-flash",
    "gemini-pro": "gemini-2.5-pro",
}


class GoogleAIStudioError(RuntimeError):
    """Raised when Google AI Studio returns an error or unexpected payload."""


def _google_model_id(model: str) -> str:
    raw = (model or "").strip()
    if not raw:
        return _google_model_id(GOOGLE_DEFAULT_MODEL)
    model_id = raw.split("/", 1)[1] if raw.startswith("google/") else raw
    return GOOGLE_MODEL_ALIASES.get(model_id, model_id)


class GoogleAIStudioClient:
    """Minimal Google AI Studio chat client using REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint_root: str = GOOGLE_ENDPOINT_ROOT,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("GOOGLE_AI_STUDIO_API_KEY", "")).strip()
        self.endpoint_root = endpoint_root
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.1, retry_backoff_seconds)

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def _endpoint(self, model: str) -> str:
        return f"{self.endpoint_root}/{_google_model_id(model)}:generateContent"

    def _query_params(self) -> Dict[str, str]:
        if not self.api_key:
            self.api_key = os.getenv("GOOGLE_AI_STUDIO_API_KEY", "").strip()
        if not self.api_key:
            raise GoogleAIStudioError("GOOGLE_AI_STUDIO_API_KEY is not set.")
        return {"key": self.api_key}

    @staticmethod
    def _convert_messages(messages: List[Dict[str, str]]) -> Dict[str, Any]:
        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []
        for item in messages:
            role = str(item.get("role", "user")).strip().lower()
            text = str(item.get("content", "")).strip()
            if not text:
                continue
            if role == "system":
                system_parts.append(text)
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        payload: Dict[str, Any] = {"contents": contents or [{"role": "user", "parts": [{"text": ""}]}]}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    @staticmethod
    def _extract_text(payload: Dict[str, Any]) -> str:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GoogleAIStudioError("Google AI Studio response parse error: missing `candidates`.")

        first = candidates[0]
        if not isinstance(first, dict):
            raise GoogleAIStudioError("Google AI Studio response parse error: `candidates[0]` invalid.")

        content = first.get("content")
        if not isinstance(content, dict):
            raise GoogleAIStudioError("Google AI Studio response parse error: missing candidate content.")

        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            raise GoogleAIStudioError("Google AI Studio response parse error: missing content parts.")

        text_parts: List[str] = []
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        if not text_parts:
            raise GoogleAIStudioError("Google AI Studio response parse error: no text parts in response.")
        return "".join(text_parts)

    @staticmethod
    def _extract_usage(payload: Dict[str, Any]) -> Dict[str, Any] | None:
        usage = payload.get("usageMetadata")
        if not isinstance(usage, dict):
            return None
        mapped = {
            "prompt_tokens": usage.get("promptTokenCount"),
            "completion_tokens": usage.get("candidatesTokenCount"),
            "total_tokens": usage.get("totalTokenCount"),
        }
        return mapped

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = GOOGLE_DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 800,
        stream: bool = False,
    ) -> Tuple[str, Dict[str, Any] | None]:
        del stream  # streaming not implemented in this client.

        payload = self._convert_messages(messages)
        payload["generationConfig"] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        }

        retryable_status_codes = {429, 500, 502, 503, 504}
        response: requests.Response | None = None
        last_request_exception: requests.RequestException | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self._endpoint(model),
                    params=self._query_params(),
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                last_request_exception = None
            except requests.RequestException as exc:
                last_request_exception = exc
                if attempt >= self.max_retries:
                    raise GoogleAIStudioError(f"Google AI Studio request failed: {exc}") from exc
                time.sleep(self.retry_backoff_seconds * (2**attempt))
                continue

            if response.status_code == 200:
                break

            if response.status_code in retryable_status_codes and attempt < self.max_retries:
                retry_after_raw = response.headers.get("Retry-After", "").strip()
                if retry_after_raw.isdigit():
                    wait_seconds = max(0.1, float(retry_after_raw))
                else:
                    wait_seconds = self.retry_backoff_seconds * (2**attempt)
                time.sleep(wait_seconds)
                continue

            body = response.text.strip()
            if response.status_code == 429:
                raise GoogleAIStudioError(
                    "Google AI Studio API rate-limited (429). "
                    f"body={body}"
                )
            if response.status_code == 404:
                raise GoogleAIStudioError(
                    "Google model not found or unsupported for generateContent. "
                    "Try a current model like `google/gemini-3.1-flash-lite-preview`, "
                    "`google/gemini-3-pro-preview`, `google/gemini-3-flash-preview`, "
                    "or `google/gemini-2.5-flash`. "
                    f"body={body}"
                )
            raise GoogleAIStudioError(
                f"Google AI Studio API error: status={response.status_code}, body={body}"
            )

        if response is None:
            if last_request_exception is not None:
                raise GoogleAIStudioError(f"Google AI Studio request failed: {last_request_exception}")
            raise GoogleAIStudioError("Google AI Studio request failed before receiving a response.")

        try:
            parsed = response.json()
        except json.JSONDecodeError as exc:
            raise GoogleAIStudioError("Google AI Studio response parse error: invalid JSON.") from exc
        if not isinstance(parsed, dict):
            raise GoogleAIStudioError(
                "Google AI Studio response parse error: root payload is not an object."
            )

        text = self._extract_text(parsed)
        usage = self._extract_usage(parsed)
        return text, usage
