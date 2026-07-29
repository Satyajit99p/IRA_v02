"""Structured logging configuration (structlog).

JSON output in production, colourised pretty console in development.
Call :func:`configure_logging` once at process startup (API lifespan,
scripts, evaluation runners), then obtain loggers anywhere with
``structlog.get_logger(__name__)``.
"""

from __future__ import annotations

import logging
import sys

import structlog

_SHARED_PROCESSORS: list[structlog.typing.Processor] = [
    structlog.contextvars.merge_contextvars,  # request-id etc. bound per request
    structlog.stdlib.add_log_level,
    structlog.stdlib.add_logger_name,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
    structlog.processors.StackInfoRenderer(),
    structlog.processors.UnicodeDecoder(),
]


def configure_logging(*, level: str = "INFO", json_output: bool = False) -> None:
    """Configure structlog and the stdlib root logger.

    Args:
        level: Minimum log level name (e.g. ``"INFO"``, ``"DEBUG"``).
        json_output: Emit one JSON object per line when ``True`` (production);
            otherwise render a colourised, human-readable console format.
    """
    log_level = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)

    renderer: structlog.typing.Processor
    if json_output:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *_SHARED_PROCESSORS,
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, third-party libs) through a basic handler
    # at the same level so nothing is silently dropped.
    logging.basicConfig(
        level=log_level,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Convenience wrapper around ``structlog.get_logger``."""
    return structlog.get_logger(name)


def bind_request_context(**kwargs: object) -> None:
    """Bind key/value pairs (e.g. request_id, session_id) to the current context.

    Bound values are attached to every log line emitted within the current
    async context. Clear with :func:`clear_request_context`.
    """
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_request_context() -> None:
    """Clear all context-bound values (call at end of request)."""
    structlog.contextvars.clear_contextvars()
