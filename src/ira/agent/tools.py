"""Reconciliation tools — the single source of truth.

The nine tool functions live here as typed methods with proper signatures and
docstrings. Every consumer derives from this module:

- ``mcp_server.py`` registers the bound methods with FastMCP, which derives
  MCP schemas from the signatures/docstrings.
- The chat agent obtains Ollama/OpenAI function-calling schemas via
  :func:`tool_schemas` and a name→callable map via :func:`tool_registry`.

This retires v01's duplicate hand-written JSON schemas in ``chat_agent.py``.

v01 defects fixed here:

1. **Tuple-unpacking bug** — v01's ``get_excel_total`` called
   ``float(total_amount)`` on the ``(total, vendor_stats)`` tuple returned by
   ``Utility.ingest_vendor_excel`` (Phase 7 change never propagated to the MCP
   path). The return value is now unpacked explicitly.
2. **Side-effecting read** — v01's ``get_excel_total`` silently inserted every
   row into Supabase on each call. Here it only reads and computes;
   persistence is an explicit, separate operation owned by
   ``services/ingestion_service.py``.
3. **Per-call connections** — every v01 DB tool opened its own
   ``psycopg2.connect``. All queries now go through the injected
   :class:`~ira.adapters.db.postgres.PostgresAdapter` pool.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from ira.adapters.db.postgres import PostgresAdapter
from ira.core.exceptions import IngestionError
from ira.models.invoice import VendorStats

RULES_COLLECTION = "invoice_reconciliation_rules"

RULES_QUERY_PREAMBLE = (
    "suggest invoicing error rules based on the following discrepancies"
)


@runtime_checkable
class BusinessRuleRetriever(Protocol):
    """Retrieval interface for business rules (implemented by rag_service).

    ``hybrid`` selects dense+sparse fusion; plain dense retrieval otherwise.
    Returns the retrieved rule texts, most relevant first.
    """

    def retrieve_rules(
        self, queries: list[str], *, n_results: int = 5, hybrid: bool = False
    ) -> list[str]: ...


# ---------------------------------------------------------------------------
# Pure helpers (no I/O beyond reading the given file)
# ---------------------------------------------------------------------------

def read_vendor_file(file_path: str) -> pd.DataFrame:
    """Load a vendor invoice CSV/Excel file into a DataFrame.

    Raises IngestionError if the file is missing, unparseable, or lacks the
    required ``ChargeAmount`` column (v01 raised a bare KeyError deep inside
    pandas).
    """
    path = Path(file_path)
    if not path.exists():
        raise IngestionError("Vendor file not found", detail={"file_path": file_path})
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path)
    except Exception as exc:
        raise IngestionError(
            "Vendor file could not be parsed",
            detail={"file_path": file_path, "error": str(exc)},
        ) from exc
    if "ChargeAmount" not in df.columns:
        raise IngestionError(
            "Vendor file is missing the required 'ChargeAmount' column",
            detail={"file_path": file_path, "columns": list(df.columns)},
        )
    return df


def compute_totals_and_vendor_stats(df: pd.DataFrame) -> tuple[float, list[VendorStats]]:
    """Total charge amount and per-vendor aggregation (v01: ingest_vendor_excel,
    minus the Supabase insert side effect)."""
    total = float(df["ChargeAmount"].fillna(0).sum())

    vendor_stats: list[VendorStats] = []
    if "VendorName" in df.columns:
        grouped = (
            df.groupby("VendorName")
            .agg(
                parcel_count=("TrackingNumber", "nunique"),
                total_amount=("ChargeAmount", "sum"),
            )
            .reset_index()
        )
        vendor_stats = [
            VendorStats(
                vendor=str(row["VendorName"]),
                parcel_count=int(row["parcel_count"]),
                total_amount=float(row["total_amount"]),
            )
            for _, row in grouped.iterrows()
        ]
    return total, vendor_stats


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class ReconciliationTools:
    """The nine reconciliation tools, with dependencies injected once."""

    def __init__(self, db: PostgresAdapter, rule_retriever: BusinessRuleRetriever) -> None:
        self._db = db
        self._rules = rule_retriever

    # -- file-based ----------------------------------------------------

    def get_excel_total(self, file_path: str) -> dict:
        """Calculate the total invoice amount from a vendor Excel/CSV file.

        Read-only: computes the total and per-vendor statistics from the
        uploaded file without persisting anything.

        Args:
            file_path: Path to the uploaded vendor invoice file (.xlsx/.csv).
        """
        df = read_vendor_file(file_path)
        total, vendor_stats = compute_totals_and_vendor_stats(df)  # explicit unpack (v01 bug #1)
        return {
            "file_path": file_path,
            "excel_total": total,
            "vendor_stats": [stats.model_dump() for stats in vendor_stats],
        }

    # -- database-backed ------------------------------------------------

    async def get_system_total(self, invoice_id: str) -> dict:
        """Retrieve the recorded invoice total from the system of record.

        Args:
            invoice_id: Invoice ID to look up.
        """
        total = await self._db.get_system_total(invoice_id)
        return {"invoice_id": invoice_id, "system_total": total}

    def compare_totals(
        self, excel_total: float, system_total: float, tolerance: float = 1e-6
    ) -> dict:
        """Compare the vendor-file total against the system total.

        Args:
            excel_total: Total computed from the vendor file.
            system_total: Total recorded in the system.
            tolerance: Absolute difference treated as a match (default 1e-6,
                matching v01 semantics).
        """
        difference = excel_total - system_total
        return {
            "excel_total": excel_total,
            "system_total": system_total,
            "difference": difference,
            "status": "MATCH" if abs(difference) < tolerance else "MISMATCH",
        }

    async def get_missing_tracking(self, invoice_id: str) -> list:
        """Find invoice lines present in the vendor file but absent from the system.

        Args:
            invoice_id: Invoice ID to check.
        """
        rows = await self._db.get_missing_tracking(invoice_id)
        return [
            {"invoiceNumber": row["invoicenumber"], "missing_count": row["missing_count"]}
            for row in rows
        ]

    async def get_duplicate_tracking(self, invoice_id: str) -> list:
        """Detect duplicate tracking numbers within an invoice.

        Args:
            invoice_id: Invoice ID to check.
        """
        rows = await self._db.get_duplicate_tracking(invoice_id)
        return [
            {
                "invoiceId": row["invoiceid"],
                "status": row["invoicelinestatus"],
                "statusMsg": row["invoicelinestatusmsg"],
                "chargeType": row["chargetype"],
                "duplicate_count": row["duplicate_count"],
            }
            for row in rows
        ]

    async def get_mismatched_invoicelines(self, invoice_id: str) -> list:
        """Surface line-level status breakdown for matched invoice lines.

        Args:
            invoice_id: Invoice ID to check.
        """
        rows = await self._db.get_mismatched_invoicelines(invoice_id)
        return [
            {
                "invoiceId": row["invoiceid"],
                "status": row["invoicelinestatus"],
                "statusMsg": row["invoicelinestatusmsg"],
                "count_lines": row["count_lines"],
            }
            for row in rows
        ]

    async def get_failed_invoicelines(self, invoice_id: str) -> list:
        """Retrieve rejected (failed) invoice lines.

        Args:
            invoice_id: Invoice ID to check.
        """
        rows = await self._db.get_failed_invoicelines(invoice_id)
        return [
            {
                "invoiceId": row["invoiceid"],
                "statusMsg": row["invoicelinestatusmsg"],
                "failedCount": row["failed_count"],
            }
            for row in rows
        ]

    async def get_discrepancies(self, invoice_id: str) -> dict:
        """Retrieve all discrepancy categories for an invoice in one call.

        Args:
            invoice_id: Invoice ID to check.
        """
        return {
            "invoice_id": invoice_id,
            "missing_tracking": await self.get_missing_tracking(invoice_id),
            "duplicate_tracking": await self.get_duplicate_tracking(invoice_id),
            "mismatched_invoicelines": await self.get_mismatched_invoicelines(invoice_id),
            "failed_invoicelines": await self.get_failed_invoicelines(invoice_id),
        }

    # -- retrieval -------------------------------------------------------

    def suggest_business_rules(
        self, status_messages: list[str], use_hybrid_search: bool = False
    ) -> dict:
        """Retrieve business rules relevant to the given invoice failure messages.

        Args:
            status_messages: Discrepancy status messages to match rules against.
            use_hybrid_search: Use dense+sparse hybrid retrieval instead of
                dense-only (v01: contextvar toggle; now an explicit argument).
        """
        rules = self._rules.retrieve_rules(
            [RULES_QUERY_PREAMBLE, *status_messages],
            n_results=5,
            hybrid=use_hybrid_search,
        )
        return {"status_messages": status_messages, "rules": rules}


# ---------------------------------------------------------------------------
# Derived registry + schemas (replaces v01 chat_agent.py hand-written schemas)
# ---------------------------------------------------------------------------

TOOL_NAMES: tuple[str, ...] = (
    "get_excel_total",
    "get_system_total",
    "compare_totals",
    "get_missing_tracking",
    "get_duplicate_tracking",
    "get_mismatched_invoicelines",
    "get_failed_invoicelines",
    "get_discrepancies",
    "suggest_business_rules",
)

_JSON_TYPES: dict[Any, dict[str, Any]] = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
}


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python type annotation to a JSON-schema fragment."""
    if annotation in _JSON_TYPES:
        return dict(_JSON_TYPES[annotation])
    origin = typing.get_origin(annotation)
    if origin is list:
        (item_type,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _annotation_to_json_schema(item_type)}
    if origin is dict:
        return {"type": "object"}
    return {"type": "string"}  # conservative fallback


def tool_registry(tools: ReconciliationTools) -> dict[str, Callable[..., Any]]:
    """Name → bound callable for every tool (sync and async)."""
    return {name: getattr(tools, name) for name in TOOL_NAMES}


def tool_schemas(tools: ReconciliationTools) -> list[dict[str, Any]]:
    """OpenAI/Ollama function-calling schemas derived from the typed signatures.

    Descriptions come from each method's docstring (first paragraph); parameter
    types come from the annotations. One source of truth — no hand-written
    schema drift.
    """
    schemas: list[dict[str, Any]] = []
    for name in TOOL_NAMES:
        func = getattr(tools, name)
        signature = inspect.signature(func)
        doc = inspect.getdoc(func) or name
        description = doc.split("\n\n")[0].strip()

        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in signature.parameters.items():
            if param_name == "self":
                continue
            properties[param_name] = _annotation_to_json_schema(param.annotation)
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
        )
    return schemas
