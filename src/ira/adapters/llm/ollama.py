"""Async Ollama provider.

v01 called the sync ``ollama`` module functions directly from the chat agent
and orchestrator, and normalized responses in `response_handler.py`. Here the
async SDK client is wrapped, the shared retry policy from ``ira.core.retry``
is applied (no duplicated retry logic), and normalization happens in-adapter,
returning the typed :class:`~ira.adapters.llm.base.LLMResponse`.
"""

from __future__ import annotations

from typing import Any

import ollama
import structlog

from ira.adapters.llm.base import LLMResponse, LLMToolCall
from ira.core.exceptions import LLMProviderError
from ira.core.retry import OLLAMA_RETRYABLE, make_llm_retry

_log = structlog.get_logger(__name__)


class OllamaProvider:
    """Ollama chat-completion provider conforming to the LLMProvider Protocol."""

    provider_name = "ollama"

    def __init__(
        self,
        host: str = "http://localhost:11434",
        default_model: str = "llama3.2",
        *,
        timeout_seconds: int = 120,
        max_attempts: int = 3,
    ) -> None:
        self._client = ollama.AsyncClient(host=host, timeout=timeout_seconds)
        self._default_model = default_model
        self._retry = make_llm_retry(OLLAMA_RETRYABLE, max_attempts=max_attempts)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """One chat completion with retry on transient connection errors."""
        if not messages:
            raise LLMProviderError(
                "Messages list cannot be empty", provider=self.provider_name
            )
        used_model = model or self._default_model
        options = dict(kwargs.pop("options", {}) or {})
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        @self._retry
        async def _invoke() -> Any:
            return await self._client.chat(
                model=used_model,
                messages=messages,
                tools=tools,
                options=options or None,
                **kwargs,
            )

        try:
            response = await _invoke()
        except OLLAMA_RETRYABLE as exc:
            raise LLMProviderError(
                "Ollama call failed after retries",
                provider=self.provider_name,
                model=used_model,
                detail={"error": str(exc)},
            ) from exc
        except ollama.ResponseError as exc:
            raise LLMProviderError(
                "Ollama returned an error response",
                provider=self.provider_name,
                model=used_model,
                detail={"error": str(exc)},
            ) from exc

        return self._normalize(response, used_model)

    async def list_models(self) -> list[str]:
        """Locally available Ollama model names."""
        try:
            listing = await self._client.list()
        except (*OLLAMA_RETRYABLE, ollama.ResponseError) as exc:
            raise LLMProviderError(
                "Failed to list Ollama models",
                provider=self.provider_name,
                detail={"error": str(exc)},
            ) from exc
        models = getattr(listing, "models", None) or listing.get("models", [])
        names: list[str] = []
        for entry in models:
            name = getattr(entry, "model", None) or entry.get("model") or entry.get("name")
            if name:
                names.append(str(name))
        return names

    @staticmethod
    def _normalize(response: Any, model: str) -> LLMResponse:
        """Normalize Ollama's message dict/object into an LLMResponse.

        v01's handler re-serialized arguments through a fragile
        ``arguments['objects']`` indirection; arguments are kept as the dict
        Ollama already provides.
        """
        message = response.get("message", {}) if isinstance(response, dict) else getattr(
            response, "message", {}
        )
        content = (
            message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        )
        raw_calls = (
            message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
        ) or []

        tool_calls: list[LLMToolCall] = []
        for call in raw_calls:
            function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            if function is None:
                continue
            name = (
                function.get("name") if isinstance(function, dict) else getattr(function, "name", "")
            )
            arguments = (
                function.get("arguments")
                if isinstance(function, dict)
                else getattr(function, "arguments", {})
            ) or {}
            if not name:
                _log.warning("ollama_malformed_tool_call_skipped", call=str(call))
                continue
            tool_calls.append(LLMToolCall(name=name, arguments=dict(arguments)))

        return LLMResponse(content=content, tool_calls=tool_calls, model=model, raw=response)
