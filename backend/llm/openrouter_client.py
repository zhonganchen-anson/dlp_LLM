"""OpenRouter chat client."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import requests


OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct:free"


class OpenRouterError(RuntimeError):
    """Raised when OpenRouter returns an error or unexpected payload."""


class OpenRouterClient:
    """Minimal OpenRouter chat-completions client."""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = OPENROUTER_ENDPOINT,
        http_referer: str | None = None,
        x_openrouter_title: str | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        self.endpoint = endpoint
        self.http_referer = http_referer or os.getenv("OPENROUTER_HTTP_REFERER", "").strip() or None
        self.x_openrouter_title = (
            x_openrouter_title or os.getenv("OPENROUTER_APP_TITLE", "").strip() or None
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.1, retry_backoff_seconds)

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            self.api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set.")
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_openrouter_title:
            headers["X-OpenRouter-Title"] = self.x_openrouter_title
        return headers

    @staticmethod
    def _extract_text(payload: Dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OpenRouterError("OpenRouter response parse error: missing `choices`.")

        first = choices[0]
        if not isinstance(first, dict):
            raise OpenRouterError("OpenRouter response parse error: `choices[0]` is invalid.")

        message = first.get("message")
        if not isinstance(message, dict):
            raise OpenRouterError("OpenRouter response parse error: missing `choices[0].message`.")

        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            if parts:
                return "".join(parts)
        raise OpenRouterError("OpenRouter response parse error: missing text content.")

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 800,
        stream: bool = False,
    ) -> Tuple[str, Dict[str, Any] | None]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        retryable_status_codes = {429, 500, 502, 503, 504}
        response: requests.Response | None = None
        last_request_exception: requests.RequestException | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.endpoint,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                last_request_exception = None
            except requests.RequestException as exc:
                last_request_exception = exc
                if attempt >= self.max_retries:
                    raise OpenRouterError(f"OpenRouter request failed: {exc}") from exc
                wait_seconds = self.retry_backoff_seconds * (2**attempt)
                time.sleep(wait_seconds)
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
                raise OpenRouterError(
                    "OpenRouter API rate-limited (429). "
                    f"body={body}"
                )
            raise OpenRouterError(
                f"OpenRouter API error: status={response.status_code}, body={body}"
            )

        if response is None:
            if last_request_exception is not None:
                raise OpenRouterError(f"OpenRouter request failed: {last_request_exception}")
            raise OpenRouterError("OpenRouter request failed before receiving a response.")

        try:
            parsed = response.json()
        except json.JSONDecodeError as exc:
            raise OpenRouterError("OpenRouter response parse error: invalid JSON.") from exc

        if not isinstance(parsed, dict):
            raise OpenRouterError("OpenRouter response parse error: root payload is not an object.")

        text = self._extract_text(parsed)
        usage = parsed.get("usage")
        if usage is not None and not isinstance(usage, dict):
            usage = None
        return text, usage
