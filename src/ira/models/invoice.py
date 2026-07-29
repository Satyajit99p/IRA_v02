"""Invoice reconciliation domain models (pydantic v2).

Replaces v01's loosely-typed structures: the `InvoiceState` TypedDict fields
(`langgraph_orchestrator.py`), the `list[dict]` vendor stats, and
`backend/app/models/reconciliation.py`. Adds validation v01 never enforced:
non-negative amounts/counts and required, non-blank identifiers.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ReconciliationStatus(StrEnum):
    """Overall outcome of comparing vendor totals against the system of record."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"


class DiscrepancyType(StrEnum):
    """Categories of line-level discrepancies (mirrors v01's four query types)."""

    MISSING_TRACKING = "missing_tracking"
    DUPLICATE_TRACKING = "duplicate_tracking"
    MISMATCHED_INVOICELINE = "mismatched_invoiceline"
    FAILED_INVOICELINE = "failed_invoiceline"


def _require_non_blank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


class InvoiceLine(BaseModel):
    """A single line from a vendor invoice file (v01: raw DataFrame row dict)."""

    model_config = ConfigDict(frozen=True)

    tracking_number: str = Field(..., min_length=1, description="Parcel tracking number.")
    invoice_number: str = Field(..., min_length=1, description="Vendor invoice number.")
    charge_type: str = Field(default="", description="Charge category (freight, fuel, ...).")
    charge_amount: float = Field(..., ge=0, description="Line charge amount; non-negative.")
    vendor_name: str = Field(..., min_length=1, description="Vendor the line belongs to.")

    _strip_tracking = field_validator("tracking_number", "invoice_number", "vendor_name")(
        _require_non_blank
    )


class VendorStats(BaseModel):
    """Per-vendor aggregation of an ingested invoice file (v01: list[dict])."""

    model_config = ConfigDict(frozen=True)

    vendor: str = Field(..., min_length=1, description="Vendor name.")
    parcel_count: int = Field(..., ge=0, description="Distinct tracking numbers for the vendor.")
    total_amount: float = Field(..., ge=0, description="Sum of charge amounts for the vendor.")

    _strip_vendor = field_validator("vendor")(_require_non_blank)


class Discrepancy(BaseModel):
    """A single detected discrepancy (v01: shape-varying dicts per query type)."""

    model_config = ConfigDict(frozen=True)

    type: DiscrepancyType
    invoice_number: str | None = Field(
        default=None, description="Invoice number the discrepancy relates to, when known."
    )
    tracking_number: str | None = Field(
        default=None, description="Tracking number the discrepancy relates to, when known."
    )
    description: str = Field(default="", description="Human-readable summary of the issue.")
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Raw query payload for this discrepancy (type-specific columns).",
    )


class ReconciliationSummary(BaseModel):
    """Financial summary of a reconciliation run."""

    excel_total: float = Field(..., ge=0, description="Total from the vendor file.")
    system_total: float = Field(..., ge=0, description="Total recorded in the system.")
    difference: float = Field(..., description="excel_total - system_total (signed).")


class DiscrepancyCounts(BaseModel):
    """Issue counts per discrepancy category (v01: ReconciliationIssues)."""

    missing_tracking: int = Field(default=0, ge=0)
    duplicate_tracking: int = Field(default=0, ge=0)
    mismatched_invoicelines: int = Field(default=0, ge=0)
    failed_invoicelines: int = Field(default=0, ge=0)

    @property
    def total(self) -> int:
        return (
            self.missing_tracking
            + self.duplicate_tracking
            + self.mismatched_invoicelines
            + self.failed_invoicelines
        )


class ReconciliationReport(BaseModel):
    """Complete result of a reconciliation run (v01: `final_report` dict +
    `ReconciliationReport` API model, unified)."""

    invoice_id: str = Field(..., min_length=1, description="Invoice ID that was reconciled.")
    status: ReconciliationStatus
    summary: ReconciliationSummary
    counts: DiscrepancyCounts = Field(default_factory=DiscrepancyCounts)
    discrepancies: list[Discrepancy] = Field(
        default_factory=list, description="Line-level discrepancy details."
    )
    business_rules: list[str] = Field(
        default_factory=list, description="Business rules retrieved for the analysis."
    )
    analysis: str = Field(default="", description="LLM analysis of the discrepancies.")
    vendor_stats: list[VendorStats] = Field(
        default_factory=list, description="Per-vendor parcel count and charge amount."
    )
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    _strip_invoice_id = field_validator("invoice_id")(_require_non_blank)
