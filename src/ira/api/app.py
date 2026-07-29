"""FastAPI application factory + lifespan.

Successor to v01 `backend/app/main.py`. Differences:

- **No ``sys.path.insert`` hacks** — ``ira`` is an installable src-layout
  package, so imports just work.
- **No WebSocket endpoint or ConnectionManager** — dropped per the approved
  plan; process steps travel inline in HTTP responses.
- **No public static ``/uploads`` mount** — uploaded files are only reachable
  through the files API routes.
- All adapters are built once in the lifespan from settings and wired into
  services via the :class:`~ira.api.deps.Container` (v01 used module-level
  singletons and per-request service construction).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ira.adapters.db.postgres import PostgresAdapter
from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.adapters.llm.base import LLMProvider
from ira.adapters.llm.ollama import OllamaProvider
from ira.adapters.llm.openai_compat import OpenAICompatProvider
from ira.adapters.storage import blob_storage_from_settings
from ira.adapters.vectorstore.chroma import ChromaAdapter
from ira.agent.orchestrator import ReconciliationOrchestrator
from ira.agent.router import ToolRouter
from ira.agent.tools import ReconciliationTools
from ira.agent.tracing import tracer_from_settings
from ira.api.deps import Container
from ira.api.routes import chat, documents, files, health, models, reconciliation
from ira.core.logging import configure_logging
from ira.core.settings import Settings, get_settings
from ira.services.chat_service import ChatService
from ira.services.context_service import ContextService
from ira.services.document_service import DocumentService
from ira.services.ingestion_service import IngestionService
from ira.services.rag_service import RagService
from ira.services.reconciliation_service import ReconciliationService

_log = structlog.get_logger(__name__)

API_VERSION = "2.0.0"


async def build_container(settings: Settings) -> Container:
    """Construct all adapters and services from settings (called in lifespan)."""
    db = await PostgresAdapter.connect(
        settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    )

    chat_db: SupabaseAdapter | None = None
    if settings.supabase_configured:
        chat_db = SupabaseAdapter(settings.supabase_url, settings.supabase_key)
    else:
        _log.warning("supabase_unconfigured_chat_endpoints_disabled")

    vectorstore = ChromaAdapter.from_settings(settings)
    storage = blob_storage_from_settings(settings)

    llm_providers: dict[str, LLMProvider] = {
        "ollama": OllamaProvider(
            host=settings.ollama_host,
            default_model=settings.default_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            max_attempts=settings.llm_max_attempts,
        )
    }
    if settings.openai_configured:
        llm_providers["openai"] = OpenAICompatProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
            max_attempts=settings.llm_max_attempts,
        )
    primary_llm = llm_providers["ollama"]

    rag = RagService(
        vectorstore,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    tools = ReconciliationTools(db, rag)
    ingestion = IngestionService(db)
    orchestrator = ReconciliationOrchestrator(
        tools,
        primary_llm,
        model=settings.default_model,
        tracer=tracer_from_settings(settings),
        tolerance=settings.financial_tolerance,
        persist_vendor_lines=ingestion.replace_invoice_lines,
    )

    chat_service: ChatService | None = None
    if chat_db is not None:
        context = ContextService(chat_db, storage, primary_llm, settings)
        chat_service = ChatService(
            chat_db,
            tools,
            primary_llm,
            context,
            settings,
            router=ToolRouter.for_tools(tools),  # lazy — no model download here
            rag=rag,
        )

    return Container(
        settings=settings,
        db=db,
        chat_db=chat_db,
        llm_providers=llm_providers,
        chat_service=chat_service,
        reconciliation_service=ReconciliationService(orchestrator),
        document_service=DocumentService(rag),
        ingestion_service=ingestion,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json_output=settings.is_production)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _log.info("api_starting", environment=settings.environment, version=API_VERSION)
        container = await build_container(settings)
        app.state.container = container
        if await container.db.ping():
            _log.info("database_connection_ok")
        else:
            _log.warning("database_ping_failed")
        yield
        await container.db.close()
        _log.info("api_shutdown_complete")

    app = FastAPI(
        title="Invoice Reconciliation Agent API",
        description="AI-powered invoice reconciliation: chat, documents, and "
        "structured reconciliation runs.",
        version=API_VERSION,
        docs_url="/docs" if settings.is_development else None,
        redoc_url="/redoc" if settings.is_development else None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health.router, tags=["health"])
    app.include_router(chat.router, prefix="/api/v1", tags=["chat"])
    app.include_router(files.router, prefix="/api/v1", tags=["files"])
    app.include_router(models.router, prefix="/api/v1", tags=["models"])
    app.include_router(reconciliation.router, prefix="/api/v1", tags=["reconciliation"])
    app.include_router(documents.router, prefix="/api/v1", tags=["documents"])

    return app


def main() -> None:
    """Console entrypoint (``ira-server`` / scripts/run_server.py)."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the IRA v02 API server")
    parser.add_argument(
        "--no-reload", action="store_true", help="Disable auto-reload (dev default: on)"
    )
    args = parser.parse_args()

    settings = get_settings()
    uvicorn.run(
        "ira.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development and not args.no_reload,
    )
