"""Reconciliation service — wraps the orchestrator behind a typed API.

Successor to v01 `backend/app/services/reconciliation_service.py`. Changes:

- The compiled graph comes from the injected
  :class:`~ira.agent.orchestrator.ReconciliationOrchestrator` (v01 called
  ``build_graph()`` itself and hand-rolled a fully-populated initial state).
- The orchestrator is natively async — no ``run_in_executor`` thread hop.
- Serializes the graph's ``final_report`` into the unified
  :class:`~ira.models.invoice.ReconciliationReport` model; failures raise
  :class:`~ira.core.exceptions.ReconciliationError` (the HTTP envelope —
  success flags, timing, status codes — is the API route's concern).
- Accepts ``.csv`` in addition to ``.xlsx``/``.xls``: the ingestion tools have
  always supported CSV; v01's service rejected it inconsistently.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from typing import Any

import structlog

from ira.agent.orchestrator import ReconciliationOrchestrator
from ira.core.exceptions import ReconciliationError
from ira.models.invoice import (
    DiscrepancyCounts,
    ReconciliationReport,
    ReconciliationStatus,
    ReconciliationSummary,
    VendorStats,
)

_log = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = (".xlsx", ".xls", ".csv")


class ReconciliationService:
    """Execute end-to-end invoice reconciliation runs."""

    def __init__(self, orchestrator: ReconciliationOrchestrator) -> None:
        self._orchestrator = orchestrator

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    async def run_reconciliation(
        self,
        invoice_id: str,
        file_content: bytes,
        filename: str,
        *,
        use_hybrid_search: bool = False,
    ) -> ReconciliationReport:
        """Reconcile an uploaded vendor file (bytes) against an invoice.

        Writes the upload to a temporary file for the duration of the run and
        always cleans it up. Raises ReconciliationError on unsupported file
        types or workflow failure.
        """
        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            raise ReconciliationError(
                f"Unsupported file type; expected one of {', '.join(SUPPORTED_EXTENSIONS)}",
                detail={"filename": filename},
            )

        suffix = os.path.splitext(filename)[1]
        temp_path = await asyncio.to_thread(self._write_temp_file, file_content, suffix)
        try:
            return await self.run_reconciliation_from_path(
                invoice_id, temp_path, use_hybrid_search=use_hybrid_search
            )
        finally:
            await asyncio.to_thread(self._remove_quietly, temp_path)

    async def run_reconciliation_from_path(
        self,
        invoice_id: str,
        file_path: str,
        *,
        use_hybrid_search: bool = False,
    ) -> ReconciliationReport:
        """Reconcile a vendor file already on disk (e.g. stored by the files API)."""
        _log.info(
            "reconciliation_run_requested",
            invoice_id=invoice_id,
            file_path=file_path,
            hybrid=use_hybrid_search,
        )
        final_report = await self._orchestrator.run(
            invoice_id, file_path, use_hybrid_search=use_hybrid_search
        )
        return self._build_report(final_report)

    # ------------------------------------------------------------------
    # Serialization: orchestrator dict → ReconciliationReport model
    # ------------------------------------------------------------------

    @staticmethod
    def _build_report(final_report: dict[str, Any]) -> ReconciliationReport:
        """Validate and type the graph's final_report (v01: _build_report)."""
        try:
            summary = ReconciliationSummary(
                excel_total=final_report["summary"]["excel_total"],
                system_total=final_report["summary"]["system_total"],
                difference=final_report["summary"]["difference"],
            )
            counts = DiscrepancyCounts(
                missing_tracking=final_report["issues"]["missing_tracking"],
                duplicate_tracking=final_report["issues"]["duplicate_tracking"],
                mismatched_invoicelines=final_report["issues"]["mismatched_invoicelines"],
                failed_invoicelines=final_report["issues"]["failed_invoicelines"],
            )
            return ReconciliationReport(
                invoice_id=final_report["invoice_id"],
                status=ReconciliationStatus(final_report["status"]),
                summary=summary,
                counts=counts,
                analysis=final_report.get("analysis", ""),
                vendor_stats=[
                    VendorStats.model_validate(stats)
                    for stats in final_report.get("vendor_stats", [])
                ],
            )
        except (KeyError, ValueError) as exc:
            raise ReconciliationError(
                "Invalid report structure from orchestrator",
                detail={"error": str(exc)},
            ) from exc

    # ------------------------------------------------------------------
    # Temp-file helpers (sync bodies, called via asyncio.to_thread)
    # ------------------------------------------------------------------

    @staticmethod
    def _write_temp_file(content: bytes, suffix: str) -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content)
            return temp_file.name

    @staticmethod
    def _remove_quietly(path: str) -> None:
        try:
            os.unlink(path)
        except OSError as exc:
            _log.warning("temp_file_cleanup_failed", path=path, error=str(exc))
