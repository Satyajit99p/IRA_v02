"""FastMCP server — thin wrapper over the tools in ``tools.py``.

v01's ``mcp_server.py`` was ~300 lines because every tool embedded its own
``psycopg2.connect`` boilerplate; here each tool is a one-line registration of
the bound method from :class:`~ira.agent.tools.ReconciliationTools`. FastMCP
derives the MCP schemas from the typed signatures and docstrings — nothing is
hand-written.

Run standalone (stdio transport)::

    python -m ira.agent.mcp_server
"""

from __future__ import annotations

import anyio
from mcp.server.fastmcp import FastMCP

from ira.agent.tools import (
    RULES_COLLECTION,
    ReconciliationTools,
    tool_registry,
)
from ira.core.logging import configure_logging
from ira.core.settings import get_settings


def create_mcp_server(
    tools: ReconciliationTools, *, name: str = "invoice-reconciliation"
) -> FastMCP:
    """Register every tool from the single source of truth on a FastMCP server."""
    mcp = FastMCP(name)
    for tool in tool_registry(tools).values():
        mcp.tool()(tool)
    return mcp


class _DenseRuleRetriever:
    """Minimal dense-only BusinessRuleRetriever for standalone server runs.

    The full retriever (with hybrid BM25 fusion) lives in
    ``services/rag_service.py`` and is injected by the API app; this fallback
    keeps ``python -m ira.agent.mcp_server`` self-contained.
    """

    def __init__(self, persist_or_settings) -> None:
        from ira.adapters.vectorstore.chroma import ChromaAdapter

        self._chroma = ChromaAdapter.from_settings(persist_or_settings)

    def retrieve_rules(
        self, queries: list[str], *, n_results: int = 5, hybrid: bool = False
    ) -> list[str]:
        hits = self._chroma.query(
            RULES_COLLECTION, query_text=" ".join(queries), n_results=n_results
        )
        return [hit.document for hit in hits]


async def _run_standalone() -> None:
    """Build dependencies from settings and serve over stdio."""
    from ira.adapters.db.postgres import PostgresAdapter

    settings = get_settings()
    configure_logging(level=settings.log_level, json_output=settings.is_production)

    db = await PostgresAdapter.connect(
        settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    )
    try:
        tools = ReconciliationTools(db, _DenseRuleRetriever(settings))
        server = create_mcp_server(tools)
        await server.run_stdio_async()
    finally:
        await db.close()


if __name__ == "__main__":
    anyio.run(_run_standalone)
