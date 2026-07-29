"""Reconciliation route: run the end-to-end pipeline for an uploaded file.

Envelope shape (``success``/``report``/``error``/``processing_time_ms``)
matches v01's ``ReconcileResponse`` so the frontend ReconciliationModal
consumes it unchanged.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from ira.api.deps import get_reconciliation_service, get_settings_dep
from ira.core.exceptions import IngestionError, ReconciliationError
from ira.core.settings import Settings
from ira.models.invoice import ReconciliationReport
from ira.services.reconciliation_service import ReconciliationService

_log = structlog.get_logger(__name__)

router = APIRouter()


class ReconcileResponse(BaseModel):
    """API envelope for a reconciliation run (v01-compatible shape)."""

    success: bool
    report: ReconciliationReport | None = None
    error: str | None = None
    processing_time_ms: int = Field(..., ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


@router.post("/reconciliation/run", response_model=ReconcileResponse)
async def run_reconciliation(
    invoice_id: str = Form(..., description="Invoice ID to reconcile against"),
    file: UploadFile = File(..., description="Vendor file (.xlsx/.xls/.csv)"),
    use_hybrid_search: bool = Form(False, description="Use hybrid dense+BM25 retrieval"),
    service: ReconciliationService = Depends(get_reconciliation_service),
    settings: Settings = Depends(get_settings_dep),
) -> ReconcileResponse:
    """Execute end-to-end invoice reconciliation for the uploaded vendor file."""
    start = time.monotonic()

    if not invoice_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invoice ID is required and cannot be empty",
        )
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Vendor file is required"
        )

    file_content = await file.read()
    if not file_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty"
        )
    if len(file_content) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File size exceeds {settings.max_file_size_bytes} byte limit",
        )

    try:
        report = await service.run_reconciliation(
            invoice_id=invoice_id.strip(),
            file_content=file_content,
            filename=file.filename,
            use_hybrid_search=use_hybrid_search,
        )
    except (ReconciliationError, IngestionError) as exc:
        _log.warning(
            "reconciliation_run_failed", invoice_id=invoice_id, error=exc.message
        )
        return ReconcileResponse(
            success=False,
            error=exc.message,
            processing_time_ms=int((time.monotonic() - start) * 1000),
        )

    return ReconcileResponse(
        success=True,
        report=report,
        processing_time_ms=int((time.monotonic() - start) * 1000),
    )
