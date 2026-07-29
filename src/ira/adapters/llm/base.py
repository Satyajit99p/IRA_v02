"""LLM provider interface and normalized response types.

Replaces v01 `agent/models/response_handler.py`: instead of a static handler
class producing loosely-typed dicts, each provider adapter normalizes its own
SDK response into the typed :class:`LLMResponse` model. Callers (services,
orchestrator) depend only on the :class:`LLMProvider` Protocol.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LLMToolCall(BaseModel):
    """A tool/function call requested by the model (normalized across providers)."""

    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Parsed arguments — always a dict, never a JSON string.",
    )


class LLMResponse(BaseModel):
    """Provider-agnostic chat response (v01: NormalizedResponse dataclass)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: str | None = Field(default=None, description="Assistant text content, if any.")
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    model: str = Field(default="", description="Model that produced the response.")
    raw: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Original SDK response for debugging; excluded from serialization.",
    )

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@runtime_checkable
class LLMProvider(Protocol):
    """Async chat-completion provider (Ollama, OpenAI-compatible, or a test fake)."""

    provider_name: str

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Run one chat completion and return the normalized response.

        Implementations apply the shared retry policy from ``ira.core.retry``
        and raise :class:`~ira.core.exceptions.LLMProviderError` once retries
        are exhausted or on non-transient failures.
        """
        ...

    async def list_models(self) -> list[str]:
        """Names of models available from this provider (for the /models API)."""
        ...
