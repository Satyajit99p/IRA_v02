"""LangGraph workflow state.

Port of the ``InvoiceState`` TypedDict from v01 `agent/langgraph_orchestrator.py`
(including the Phase-7 ``vendor_stats`` field).

Typing fixes vs v01:
- Computed fields are ``total=False`` — only ``invoice_id`` and ``file_path``
  are required at invocation; v01 declared every field required while invoking
  the graph with just two keys.
- ``business_rules`` is ``list[str]``: v01 annotated it as a list but actually
  stored a newline-joined string; v02 keeps the list and joins only when
  building the LLM prompt.
"""

from __future__ import annotations

from typing import Any, TypedDict


class InvoiceState(TypedDict, total=False):
    """State carried between reconciliation graph nodes."""

    # inputs (required at invocation)
    invoice_id: str
    file_path: str

    # computed
    excel_total: float
    system_total: float
    status: str  # MATCH / MISMATCH

    # discrepancies
    missing_tracking: list[dict[str, Any]]
    duplicate_tracking: list[dict[str, Any]]
    mismatched_invoicelines: list[dict[str, Any]]
    failed_invoicelines: list[dict[str, Any]]

    # rules + llm output
    business_rules: list[str]
    analysis: str

    final_report: dict[str, Any]

    # options
    use_hybrid_search: bool
    vendor_stats: list[dict[str, Any]]
