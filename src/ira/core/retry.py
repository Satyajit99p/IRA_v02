"""LLM retry policy (tenacity only).

Replaces v01's ``agent/utils/retry.py``, which shipped two parallel
implementations (a manual backoff loop and a tenacity decorator). v02 keeps
exactly one mechanism — tenacity — with the same semantics:

- ``max_attempts`` total tries (default 3)
- exponential backoff with jitter, capped (default 1s → 10s)
- only provider-specific *transient* errors trigger a retry; everything else
  (auth failures, bad requests) re-raises immediately
- a WARNING log before each retry sleep

The decorators work on both sync and async callables.
"""

from __future__ import annotations

from typing import Final

import httpx
import openai
import structlog
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

_log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Provider-specific retryable exception sets (carried over from v01)
# ---------------------------------------------------------------------------

OPENAI_RETRYABLE: Final[tuple[type[BaseException], ...]] = (
    openai.RateLimitError,       # 429 — quota / throttle
    openai.APIConnectionError,   # network failure
    openai.APITimeoutError,      # request timed out
    openai.InternalServerError,  # 500 on provider side
)
# Non-retryable OpenAI errors (AuthenticationError, BadRequestError, ...) are
# intentionally excluded — they are config/programming errors, not transient.

OLLAMA_RETRYABLE: Final[tuple[type[BaseException], ...]] = (
    httpx.ConnectError,          # Ollama server not reachable
    httpx.TimeoutException,      # request timed out
    httpx.RemoteProtocolError,   # server closed connection unexpectedly
)


def _log_before_sleep(retry_state: RetryCallState) -> None:
    """Structured WARNING before each retry sleep."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    _log.warning(
        "llm_call_retrying",
        attempt=retry_state.attempt_number,
        wait_seconds=round(retry_state.next_action.sleep, 2) if retry_state.next_action else None,
        error_type=type(exc).__name__ if exc else None,
        error=str(exc) if exc else None,
        callable=getattr(retry_state.fn, "__qualname__", repr(retry_state.fn)),
    )


def make_llm_retry(
    retryable_exceptions: tuple[type[BaseException], ...],
    *,
    max_attempts: int = 3,
    backoff_min_seconds: float = 1.0,
    backoff_max_seconds: float = 10.0,
):
    """Build a tenacity ``@retry`` decorator for a given provider's transient errors.

    Args:
        retryable_exceptions: Exception types that warrant a retry.
        max_attempts: Total tries before the last exception is re-raised.
        backoff_min_seconds: Initial backoff delay.
        backoff_max_seconds: Backoff cap.

    Example::

        @make_llm_retry(OLLAMA_RETRYABLE, max_attempts=4)
        async def generate(...): ...
    """
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(
            initial=backoff_min_seconds,
            max=backoff_max_seconds,
        ),
        retry=retry_if_exception_type(retryable_exceptions),
        before_sleep=_log_before_sleep,
        reraise=True,
    )


# Pre-built decorators with default policy — import and apply directly:
#   from ira.core.retry import ollama_retry, openai_retry
openai_retry = make_llm_retry(OPENAI_RETRYABLE)
ollama_retry = make_llm_retry(OLLAMA_RETRYABLE)
