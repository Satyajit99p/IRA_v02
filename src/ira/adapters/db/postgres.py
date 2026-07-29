"""Async PostgreSQL adapter (asyncpg connection pool).

Replaces v01's per-call ``psycopg2.connect()`` blocks that were repeated
verbatim inside every reconciliation tool. One pool is created at application
startup (API lifespan) and injected wherever queries are needed.

Pure data access — no business logic, no side effects beyond the query itself.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self

import asyncpg
import structlog

from ira.adapters.db import queries
from ira.core.exceptions import DatabaseError

_log = structlog.get_logger(__name__)


class PostgresAdapter:
    """asyncpg pool wrapper with typed reconciliation query methods.

    Usage (app lifespan)::

        db = await PostgresAdapter.connect(settings.database_url)
        try:
            ...
        finally:
            await db.close()

    Also usable as an async context manager.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def connect(
        cls,
        dsn: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
    ) -> Self:
        """Create the connection pool. Call once at startup."""
        try:
            pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size)
        except (asyncpg.PostgresError, OSError) as exc:
            raise DatabaseError(
                "Failed to create PostgreSQL connection pool",
                detail={"error": str(exc)},
            ) from exc
        _log.info("postgres_pool_created", min_size=min_size, max_size=max_size)
        return cls(pool)

    async def close(self) -> None:
        """Close the pool. Call once at shutdown."""
        await self._pool.close()
        _log.info("postgres_pool_closed")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    async def _fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        try:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(query, *args)
        except asyncpg.PostgresError as exc:
            raise DatabaseError("Query failed", detail={"error": str(exc)}) from exc
        return [dict(row) for row in rows]

    async def _fetchval(self, query: str, *args: Any) -> Any:
        try:
            async with self._pool.acquire() as conn:
                return await conn.fetchval(query, *args)
        except asyncpg.PostgresError as exc:
            raise DatabaseError("Query failed", detail={"error": str(exc)}) from exc

    async def ping(self) -> bool:
        """Health check: returns True if the database answers."""
        try:
            return await self._fetchval("SELECT 1;") == 1
        except DatabaseError:
            return False

    # ------------------------------------------------------------------
    # Typed reconciliation queries (v01: inline in each MCP tool)
    # ------------------------------------------------------------------

    async def get_system_total(self, invoice_id: str) -> float:
        """Total recorded amount for an invoice in the system of record."""
        total = await self._fetchval(queries.TOTAL_AMOUNT, invoice_id)
        return float(total) if total is not None else 0.0

    async def get_missing_tracking(self, invoice_id: str) -> list[dict[str, Any]]:
        """Lines present in the vendor file but absent from the system.

        Rows: ``invoicenumber``, ``missing_count``.
        """
        return await self._fetch(queries.MISSING_PARCELS, invoice_id)

    async def get_duplicate_tracking(self, invoice_id: str) -> list[dict[str, Any]]:
        """Duplicate tracking numbers within an invoice.

        Rows: ``invoiceid``, ``invoicelinestatus``, ``invoicelinestatusmsg``,
        ``chargetype``, ``duplicate_count``.
        """
        return await self._fetch(queries.DUPLICATE_PARCELS, invoice_id)

    async def get_mismatched_invoicelines(self, invoice_id: str) -> list[dict[str, Any]]:
        """Line-level status breakdown for matched lines.

        Rows: ``invoiceid``, ``invoicelinestatus``, ``invoicelinestatusmsg``,
        ``count_lines``.
        """
        return await self._fetch(queries.MISMATCHED_PARCELS, invoice_id)

    async def get_failed_invoicelines(self, invoice_id: str) -> list[dict[str, Any]]:
        """Rejected invoice lines.

        Rows: ``invoiceid``, ``invoicelinestatusmsg``, ``failed_count``.
        """
        return await self._fetch(queries.FAILED_PARCELS, invoice_id)

    # ------------------------------------------------------------------
    # Writes (called explicitly by ingestion_service — never as a side
    # effect of a read; see inventory §4 item 2)
    # ------------------------------------------------------------------

    @staticmethod
    def _quote_identifier(name: str) -> str:
        """Safely quote a SQL identifier (column names come from file headers)."""
        return '"' + name.lower().replace('"', '""') + '"'

    async def insert_vendor_invoice_lines(self, rows: list[dict[str, Any]]) -> int:
        """Bulk-insert vendor invoice lines. Returns the number of rows inserted."""
        if not rows:
            return 0
        columns = list(rows[0].keys())
        col_list = ", ".join(self._quote_identifier(c) for c in columns)
        placeholders = ", ".join(f"${i + 1}" for i in range(len(columns)))
        query = f"INSERT INTO vendorinvoiceline ({col_list}) VALUES ({placeholders});"
        try:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    await conn.executemany(
                        query, [tuple(row[c] for c in columns) for row in rows]
                    )
        except asyncpg.PostgresError as exc:
            raise DatabaseError(
                "Vendor invoice line insert failed",
                detail={"error": str(exc), "rows": len(rows)},
            ) from exc
        return len(rows)

    async def replace_vendor_invoice_lines(
        self, invoice_number: str, rows: list[dict[str, Any]]
    ) -> int:
        """Atomically replace an invoice's vendor lines (delete + insert).

        Replace semantics make reconciliation re-runs idempotent — v01's
        insert-on-every-read duplicated rows on retry.
        """
        try:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "DELETE FROM vendorinvoiceline WHERE invoicenumber = $1;",
                        invoice_number,
                    )
                    if rows:
                        columns = list(rows[0].keys())
                        col_list = ", ".join(self._quote_identifier(c) for c in columns)
                        placeholders = ", ".join(f"${i + 1}" for i in range(len(columns)))
                        await conn.executemany(
                            f"INSERT INTO vendorinvoiceline ({col_list}) "
                            f"VALUES ({placeholders});",
                            [tuple(row[c] for c in columns) for row in rows],
                        )
        except asyncpg.PostgresError as exc:
            raise DatabaseError(
                "Vendor invoice line replace failed",
                detail={"error": str(exc), "invoice_number": invoice_number},
            ) from exc
        return len(rows)
