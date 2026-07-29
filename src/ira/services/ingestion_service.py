"""Vendor invoice ingestion service.

Successor to v01 `service/utilities.py` (`Utility.ingest_vendor_excel`), which
was a do-everything function: it read the file, **silently inserted every row
into Supabase**, and returned a ``(total, vendor_stats)`` tuple — the side
effect that corrupted re-runs and the tuple that broke the MCP path.

v02 splits it into two clear operations:

- :meth:`IngestionService.parse_excel` — pure computation, no I/O side
  effects beyond reading the given file.
- :meth:`IngestionService.persist_invoice_lines` — an **explicit** database
  write through the injected adapter. Nothing persists unless a caller asks.

Also fixed:
- Proper class with dependency-injected adapters (v01's ``Utility`` used
  implicit-static methods — ``def ingest_vendor_excel(file_path):`` with no
  ``self``/``@staticmethod``).
- ``Utility.select_tool`` (dead stub, body ``pass``) is dropped entirely —
  routing is ``agent/router.py``'s job.

Parsing primitives (:func:`~ira.agent.tools.read_vendor_file`,
:func:`~ira.agent.tools.compute_totals_and_vendor_stats`) are shared with the
read-only ``get_excel_total`` tool so file semantics can never drift between
the tool path and the ingestion path.
"""

from __future__ import annotations

from typing import Any

import structlog

from ira.adapters.db.postgres import PostgresAdapter
from ira.agent.tools import compute_totals_and_vendor_stats, read_vendor_file
from ira.core.exceptions import IngestionError
from ira.models.invoice import VendorStats

_log = structlog.get_logger(__name__)

#: Columns the persistence flow requires (v01 README contract).
REQUIRED_LINE_COLUMNS = ("TrackingNumber", "InvoiceNumber", "ChargeType", "ChargeAmount")

#: Columns persisted to the database — anything else in the file is dropped,
#: so arbitrary spreadsheet headers can never reach SQL identifiers.
PERSISTED_COLUMNS = (*REQUIRED_LINE_COLUMNS, "VendorName")


class IngestionService:
    """Parse vendor invoice files and (explicitly) persist their lines."""

    def __init__(self, db: PostgresAdapter) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Pure operations (no write side effects)
    # ------------------------------------------------------------------

    def parse_excel(self, file_path: str) -> tuple[float, list[VendorStats]]:
        """Compute the total charge amount and per-vendor stats from a file.

        Pure: reads the CSV/XLSX and computes — never touches the database.

        Raises IngestionError on missing/unparseable files or a missing
        ``ChargeAmount`` column.
        """
        df = read_vendor_file(file_path)
        return compute_totals_and_vendor_stats(df)

    def extract_invoice_lines(self, file_path: str) -> list[dict[str, Any]]:
        """Read the file's rows as records suitable for persistence.

        Validates the column contract v01 only documented in the README
        (``TrackingNumber``, ``InvoiceNumber``, ``ChargeType`` plus
        ``ChargeAmount``); raises IngestionError when columns are missing.
        Only whitelisted columns are kept — arbitrary file headers never
        become SQL identifiers.
        """
        df = read_vendor_file(file_path)
        missing = [col for col in REQUIRED_LINE_COLUMNS if col not in df.columns]
        if missing:
            raise IngestionError(
                "Vendor file is missing columns required for persistence",
                detail={"file_path": file_path, "missing_columns": missing},
            )
        keep = [col for col in PERSISTED_COLUMNS if col in df.columns]
        return df[keep].to_dict(orient="records")

    # ------------------------------------------------------------------
    # Explicit persistence (the write v01 hid inside a read)
    # ------------------------------------------------------------------

    async def persist_invoice_lines(self, lines: list[dict[str, Any]]) -> None:
        """Write vendor invoice lines to the database.

        Explicit and separate from parsing: callers opt in to persistence,
        so recomputing a total can never duplicate rows again.
        """
        if not lines:
            _log.info("invoice_lines_persist_skipped_empty")
            return
        inserted = await self._db.insert_vendor_invoice_lines(lines)
        _log.info("invoice_lines_persisted", rows=inserted)

    async def replace_invoice_lines(self, file_path: str) -> int:
        """Replace an invoice's vendor lines with the file's contents (idempotent).

        Used by the reconciliation workflow so the discrepancy queries see the
        current vendor submission; re-runs cannot duplicate rows (the v01
        insert-side-effect bug).
        """
        lines = self.extract_invoice_lines(file_path)
        if not lines:
            return 0
        invoice_number = str(lines[0]["InvoiceNumber"])
        replaced = await self._db.replace_vendor_invoice_lines(invoice_number, lines)
        _log.info("invoice_lines_replaced", invoice_number=invoice_number, rows=replaced)
        return replaced

    # ------------------------------------------------------------------
    # Convenience composition
    # ------------------------------------------------------------------

    async def ingest_file(
        self, file_path: str, *, persist: bool = False
    ) -> tuple[float, list[VendorStats]]:
        """Parse a vendor file and optionally persist its lines.

        The v01 behaviour (parse + always insert) is available as
        ``ingest_file(path, persist=True)`` — but only ever by explicit choice.
        """
        total, vendor_stats = self.parse_excel(file_path)
        if persist:
            await self.persist_invoice_lines(self.extract_invoice_lines(file_path))
        return total, vendor_stats
