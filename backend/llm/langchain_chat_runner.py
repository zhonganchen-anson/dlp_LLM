"""LangChain-backed chat execution for provider-specific models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ChatRunResult:
    content: str
    usage: Dict[str, Any] | None


class LangChainChatRunner:
    """Invokes provider models through LangChain with prior message history."""

    def __init__(self, timeout_seconds: float = 90.0, max_retries: int = 2) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> Dict[str, Any] | None:
        if not isinstance(raw_usage, dict):
            return None
        prompt_tokens = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
        completion_tokens = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
        total_tokens = raw_usage.get("total_tokens")
        payload = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        extra_keys = [key for key in raw_usage.keys() if key not in {"prompt_tokens", "completion_tokens", "total_tokens"}]
        for key in extra_keys:
            payload[key] = raw_usage[key]
        return payload

    @staticmethod
    def _message_text(message: Any) -> str:
        text_value = getattr(message, "text", None)
        if isinstance(text_value, str) and text_value:
            return text_value

        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return str(content or "")

    @staticmethod
    def _history_messages(history: List[Dict[str, str]]) -> List[Any]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        resolved: List[Any] = []
        for item in history:
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", ""))
            if not content:
                continue
            if role == "assistant":
                resolved.append(AIMessage(content=content))
            elif role == "system":
                resolved.append(SystemMessage(content=content))
            else:
                resolved.append(HumanMessage(content=content))
        return resolved

    def _build_openrouter_model(self, model: str, temperature: float, max_tokens: int) -> Any:
        from langchain_openai import ChatOpenAI

        api_key = (os.getenv("OPENROUTER_API_KEY", "") or "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")

        headers: Dict[str, str] = {}
        http_referer = (os.getenv("OPENROUTER_HTTP_REFERER", "") or "").strip()
        title = (os.getenv("OPENROUTER_APP_TITLE", "") or "").strip()
        if http_referer:
            headers["HTTP-Referer"] = http_referer
        if title:
            headers["X-OpenRouter-Title"] = title

        return ChatOpenAI(
            model=model,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers=headers or None,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )

    def _build_google_model(self, model: str, temperature: float, max_tokens: int) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = (os.getenv("GOOGLE_AI_STUDIO_API_KEY", "") or "").strip()
        if not api_key:
            raise RuntimeError("GOOGLE_AI_STUDIO_API_KEY is not set.")

        return ChatGoogleGenerativeAI(
            model=model.split("/", 1)[1] if model.startswith("google/") else model,
            google_api_key=api_key,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )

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
    ) -> ChatRunResult:
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("history"),
                ("human", "{input}"),
            ]
        )

        if provider == "google_ai_studio":
            chat_model = self._build_google_model(model=model, temperature=temperature, max_tokens=max_tokens)
        else:
            chat_model = self._build_openrouter_model(model=model, temperature=temperature, max_tokens=max_tokens)

        response = (prompt | chat_model).invoke(
            {
                "history": self._history_messages(history),
                "input": user_prompt,
            }
        )
        return ChatRunResult(
            content=self._message_text(response),
            usage=self._normalize_usage(getattr(response, "usage_metadata", None)),
        )
