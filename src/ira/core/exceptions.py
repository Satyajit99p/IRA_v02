"""Domain exception hierarchy.

All application code raises (and catches) these instead of bare ``Exception``.
Adapters translate SDK-specific errors into the corresponding domain error so
services and API routes never depend on third-party exception types.
"""

from __future__ import annotations


class IRAError(Exception):
    """Base class for all IRA domain errors."""

    def __init__(self, message: str, *, detail: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or {}


class ConfigurationError(IRAError):
    """Invalid or missing configuration (raised at startup, not per-request)."""


class IngestionError(IRAError):
    """Vendor invoice file could not be parsed or persisted (bad format, missing columns)."""


class ReconciliationError(IRAError):
    """Reconciliation workflow failed (orchestrator/node failure, invalid invoice id)."""


class DatabaseError(IRAError):
    """Relational database operation failed (connection, query, transaction)."""


class VectorStoreError(IRAError):
    """Vector store operation failed (embedding upsert, retrieval, collection delete)."""


class StorageError(IRAError):
    """Blob storage operation failed (archive upload/download)."""


class LLMProviderError(IRAError):
    """LLM call failed after retries were exhausted, or a non-retryable provider error."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        detail: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, detail=detail)
        self.provider = provider
        self.model = model


class DocumentProcessingError(IRAError):
    """Business-rule document could not be extracted/chunked/embedded."""


class SessionNotFoundError(IRAError):
    """Chat session does not exist or has expired."""
