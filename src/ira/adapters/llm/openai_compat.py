"""Async OpenAI-compatible provider.

Port of v01 `agent/models/model_apis.py` (`LLMClient`) with:
- ``AsyncOpenAI`` instead of the sync client,
- constructor-injected credentials (v01 read ``BASE_URL``/``API_KEY`` env vars),
- the single shared retry policy from ``ira.core.retry`` (v01 wrapped calls in
  the manual ``retry_with_backoff``),
- in-adapter normalization to the typed LLMResponse (v01: response_handler.py).
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from openai import AsyncOpenAI, OpenAIError

from ira.adapters.llm.base import LLMResponse, LLMToolCall
from ira.core.exceptions import LLMProviderError
from ira.core.retry import OPENAI_RETRYABLE, make_llm_retry

_log = structlog.get_logger(__name__)


class OpenAICompatProvider:
    """Provider for OpenAI or any OpenAI-compatible endpoint."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        default_model: str = "gpt-4o-mini",
        max_attempts: int = 3,
    ) -> None:
        if not api_key:
            raise LLMProviderError(
                "OpenAI API key must be provided", provider=self.provider_name
            )
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url or None)
        self._default_model = default_model
        self._retry = make_llm_retry(OPENAI_RETRYABLE, max_attempts=max_attempts)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """One chat completion with retry on transient provider errors."""
        if not messages:
            raise LLMProviderError(
                "Messages list cannot be empty", provider=self.provider_name
            )
        used_model = model or self._default_model
        request: dict[str, Any] = {
            "model": used_model,
            "messages": messages,
            **kwargs,
        }
        if tools is not None:
            request["tools"] = tools
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        @self._retry
        async def _invoke() -> Any:
            return await self._client.chat.completions.create(**request)

        try:
            response = await _invoke()
        except OPENAI_RETRYABLE as exc:
            raise LLMProviderError(
                "OpenAI call failed after retries",
                provider=self.provider_name,
                model=used_model,
                detail={"error": str(exc)},
            ) from exc
        except OpenAIError as exc:  # non-retryable: auth, bad request, ...
            raise LLMProviderError(
                "OpenAI returned a non-retryable error",
                provider=self.provider_name,
                model=used_model,
                detail={"error": str(exc)},
            ) from exc

        return self._normalize(response, used_model)

    async def list_models(self) -> list[str]:
        """Model IDs available on the endpoint."""
        try:
            listing = await self._client.models.list()
        except OpenAIError as exc:
            raise LLMProviderError(
                "Failed to list OpenAI models",
                provider=self.provider_name,
                detail={"error": str(exc)},
            ) from exc
        return [entry.id for entry in listing.data]

    @staticmethod
    def _normalize(response: Any, model: str) -> LLMResponse:
        """Normalize a ChatCompletion into an LLMResponse.

        Malformed tool calls are skipped with a warning (v01 behaviour), and
        JSON-string arguments are parsed into dicts.
        """
        if not getattr(response, "choices", None):
            raise LLMProviderError(
                "OpenAI response has no choices", provider="openai", model=model
            )
        message = response.choices[0].message
        content = message.content
        raw_calls = getattr(message, "tool_calls", None) or []

        tool_calls: list[LLMToolCall] = []
        for call in raw_calls:
            try:
                name = call.function.name
                arguments = call.function.arguments
            except (AttributeError, TypeError) as exc:
                _log.warning("openai_malformed_tool_call_skipped", error=str(exc))
                continue
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    _log.warning(
                        "openai_tool_call_arguments_unparseable", tool=name
                    )
                    arguments = {}
            tool_calls.append(LLMToolCall(name=name, arguments=arguments or {}))

        return LLMResponse(content=content, tool_calls=tool_calls, model=model, raw=response)
