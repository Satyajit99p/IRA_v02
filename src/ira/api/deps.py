"""Dependency injection wiring for the API layer.

The lifespan in ``app.py`` builds a :class:`Container` of adapters and
services once at startup and stores it on ``app.state``. Route handlers pull
what they need through the ``Depends`` providers below — no module-level
singletons, no circular ``from backend.app.main import manager`` imports like
v01, and tests can override any provider via ``app.dependency_overrides``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import HTTPException, Request, status

from ira.adapters.db.postgres import PostgresAdapter
from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.adapters.llm.base import LLMProvider
from ira.core.settings import Settings
from ira.services.chat_service import ChatService
from ira.services.document_service import DocumentService
from ira.services.ingestion_service import IngestionService
from ira.services.reconciliation_service import ReconciliationService


@dataclass
class Container:
    """Everything the routes need, built once in the lifespan."""

    settings: Settings
    db: PostgresAdapter
    chat_db: SupabaseAdapter | None
    llm_providers: dict[str, LLMProvider]
    chat_service: ChatService | None
    reconciliation_service: ReconciliationService
    document_service: DocumentService
    ingestion_service: IngestionService
    extras: dict[str, object] = field(default_factory=dict)


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application container not initialised",
        )
    return container


def get_settings_dep(request: Request) -> Settings:
    return get_container(request).settings


def get_db(request: Request) -> PostgresAdapter:
    return get_container(request).db


def get_chat_db(request: Request) -> SupabaseAdapter:
    chat_db = get_container(request).chat_db
    if chat_db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat persistence is not configured (SUPABASE_URL/SUPABASE_KEY)",
        )
    return chat_db


def get_chat_service(request: Request) -> ChatService:
    chat_service = get_container(request).chat_service
    if chat_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat service is not available (chat persistence unconfigured)",
        )
    return chat_service


def get_reconciliation_service(request: Request) -> ReconciliationService:
    return get_container(request).reconciliation_service


def get_document_service(request: Request) -> DocumentService:
    return get_container(request).document_service


def get_ingestion_service(request: Request) -> IngestionService:
    return get_container(request).ingestion_service


def get_llm_providers(request: Request) -> dict[str, LLMProvider]:
    return get_container(request).llm_providers
