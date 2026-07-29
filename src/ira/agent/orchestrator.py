"""Reconciliation orchestrator — the ONE LangGraph StateGraph.

Merges v01's `langgraph_orchestrator.py` and `langgraph_orchestrator_traced.py`
(a full duplicate that only added decorators) into a single implementation.
Tracing is **injected**: pass any object conforming to :class:`TracerProtocol`
(the LangSmith tracer from ``agent/tracing.py``, or nothing for the built-in
no-op). The graph is decorated at node-registration time, so there is exactly
one copy of the workflow to maintain.

Node flow (identical to v01)::

    ingest_excel → compute_totals → check_mismatch
        ├─ MATCH   → generate_report → END
        └─ MISMATCH → fetch_discrepancies → retrieve_rules
                       → llm_analysis → generate_report → END

Other v01 differences:
- Dependencies (tools, LLM provider) are injected — no hard-coded ChatOllama
  or per-node DB connections; LLM retry lives in the provider adapter.
- The MATCH path no longer crashes in ``generate_report``: v01 indexed
  discrepancy keys that were never set when the totals matched; v02 defaults
  them safely.
- The hard-coded ``__main__`` invoice ID/file path is gone — parametrised
  entrypoints live in ``scripts/``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import structlog
from langgraph.graph import END, StateGraph

from ira.adapters.llm.base import LLMProvider
from ira.agent.state import InvoiceState
from ira.agent.tools import ReconciliationTools
from ira.core.exceptions import ReconciliationError

_log = structlog.get_logger(__name__)


class TracerProtocol(Protocol):
    """Decorator-factory interface implemented by ``agent/tracing.py``.

    Mirrors the four v01 tracer hooks so LangSmith spans keep the same shape.
    """

    def trace_langgraph_node(self, name: str) -> Callable[[Callable], Callable]: ...

    def trace_llm_call(self, name: str) -> Callable[[Callable], Callable]: ...

    def trace_retrieval(self, name: str) -> Callable[[Callable], Callable]: ...

    def trace_function(self, name: str) -> Callable[[Callable], Callable]: ...


class NoopTracer:
    """Default tracer: every hook returns the function unchanged."""

    def _identity(self, name: str) -> Callable[[Callable], Callable]:
        def decorator(func: Callable) -> Callable:
            return func

        return decorator

    trace_langgraph_node = _identity
    trace_llm_call = _identity
    trace_retrieval = _identity
    trace_function = _identity


ANALYSIS_PROMPT_TEMPLATE = """
You are an invoice reconciliation engine.

Missing tracking numbers: {missing_tracking}
Duplicate tracking numbers: {duplicate_tracking}
Mismatched invoicelines: {mismatched_invoicelines}
Failed invoicelines: {failed_invoicelines}

Rules:
{business_rules}

Provide structured JSON with:
- issue classification
- root cause
- recommended fixes
"""


class ReconciliationOrchestrator:
    """Deterministic reconciliation workflow with injected dependencies."""

    def __init__(
        self,
        tools: ReconciliationTools,
        llm: LLMProvider,
        *,
        model: str | None = None,
        tracer: TracerProtocol | None = None,
        tolerance: float = 1e-6,
        persist_vendor_lines: Callable[[str], Awaitable[int]] | None = None,
    ) -> None:
        """``persist_vendor_lines`` is an async callback (file_path → rows written)
        that explicitly stores the vendor submission so the discrepancy queries
        can compare against it — typically ``IngestionService.replace_invoice_lines``.
        Passed as a callback to keep the agent layer free of service imports.
        In v01 this happened as a hidden side effect of ``get_excel_total``;
        in v02 it is an explicit, idempotent (replace-semantics) workflow step.
        """
        self._tools = tools
        self._llm = llm
        self._model = model
        self._tracer = tracer or NoopTracer()
        self._tolerance = tolerance
        self._persist_vendor_lines = persist_vendor_lines
        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # Nodes (names and state shape preserved from v01)
    # ------------------------------------------------------------------

    async def _ingest_excel(self, state: InvoiceState) -> InvoiceState:
        result = self._tools.get_excel_total(state["file_path"])  # read-only in v02
        if self._persist_vendor_lines is not None:
            # Explicit, idempotent persistence so fetch_discrepancies can
            # compare the vendor submission against the system of record.
            await self._persist_vendor_lines(state["file_path"])
        return {
            **state,
            "excel_total": result["excel_total"],
            "vendor_stats": result["vendor_stats"],
        }

    async def _compute_totals(self, state: InvoiceState) -> InvoiceState:
        result = await self._tools.get_system_total(state["invoice_id"])
        return {**state, "system_total": result["system_total"]}

    def _check_mismatch(self, state: InvoiceState) -> InvoiceState:
        result = self._tools.compare_totals(
            state["excel_total"], state["system_total"], tolerance=self._tolerance
        )
        return {**state, "status": result["status"]}

    async def _fetch_discrepancies(self, state: InvoiceState) -> InvoiceState:
        result = await self._tools.get_discrepancies(state["invoice_id"])
        return {
            **state,
            "missing_tracking": result["missing_tracking"],
            "duplicate_tracking": result["duplicate_tracking"],
            "mismatched_invoicelines": result["mismatched_invoicelines"],
            "failed_invoicelines": result["failed_invoicelines"],
        }

    def _retrieve_rules(self, state: InvoiceState) -> InvoiceState:
        status_messages = [d["statusMsg"] for d in state.get("failed_invoicelines", [])]
        result = self._tools.suggest_business_rules(
            status_messages, use_hybrid_search=state.get("use_hybrid_search", False)
        )
        return {**state, "business_rules": result["rules"]}

    async def _llm_analysis(self, state: InvoiceState) -> InvoiceState:
        prompt = ANALYSIS_PROMPT_TEMPLATE.format(
            missing_tracking=state.get("missing_tracking", []),
            duplicate_tracking=state.get("duplicate_tracking", []),
            mismatched_invoicelines=state.get("mismatched_invoicelines", []),
            failed_invoicelines=state.get("failed_invoicelines", []),
            business_rules="\n".join(state.get("business_rules", [])),
        )
        response = await self._llm.chat(
            [{"role": "user", "content": prompt}], model=self._model
        )
        return {**state, "analysis": response.content or ""}

    def _generate_report(self, state: InvoiceState) -> InvoiceState:
        # .get() defaults keep the MATCH fast-path safe (v01 crashed here).
        missing = state.get("missing_tracking", [])
        duplicate = state.get("duplicate_tracking", [])
        mismatched = state.get("mismatched_invoicelines", [])
        failed = state.get("failed_invoicelines", [])
        return {
            **state,
            "final_report": {
                "invoice_id": state["invoice_id"],
                "status": state["status"],
                "summary": {
                    "excel_total": state["excel_total"],
                    "system_total": state["system_total"],
                    "difference": state["excel_total"] - state["system_total"],
                },
                "issues": {
                    "missing_tracking": len(missing),
                    "duplicate_tracking": len(duplicate),
                    "mismatched_invoicelines": len(mismatched),
                    "failed_invoicelines": len(failed),
                },
                "analysis": state.get("analysis", ""),
                "vendor_stats": state.get("vendor_stats", []),
            },
        }

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------

    def _build_graph(self) -> Any:
        """Wire the StateGraph, applying the injected tracer to every node."""
        trace = self._tracer
        builder = StateGraph(InvoiceState)

        builder.add_node("ingest_excel", trace.trace_langgraph_node("ingest_excel")(self._ingest_excel))
        builder.add_node("compute_totals", trace.trace_langgraph_node("compute_totals")(self._compute_totals))
        builder.add_node("check_mismatch", trace.trace_langgraph_node("check_mismatch")(self._check_mismatch))
        builder.add_node(
            "fetch_discrepancies",
            trace.trace_langgraph_node("fetch_discrepancies")(self._fetch_discrepancies),
        )
        builder.add_node("retrieve_rules", trace.trace_retrieval("business_rules")(self._retrieve_rules))
        builder.add_node("llm_analysis", trace.trace_llm_call("llm_analysis")(self._llm_analysis))
        builder.add_node(
            "generate_report", trace.trace_langgraph_node("generate_report")(self._generate_report)
        )

        builder.set_entry_point("ingest_excel")
        builder.add_edge("ingest_excel", "compute_totals")
        builder.add_edge("compute_totals", "check_mismatch")

        def route(state: InvoiceState) -> str:
            return state["status"]

        builder.add_conditional_edges(
            "check_mismatch",
            route,
            {"MATCH": "generate_report", "MISMATCH": "fetch_discrepancies"},
        )

        builder.add_edge("fetch_discrepancies", "retrieve_rules")
        builder.add_edge("retrieve_rules", "llm_analysis")
        builder.add_edge("llm_analysis", "generate_report")
        builder.add_edge("generate_report", END)

        return builder.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        invoice_id: str,
        file_path: str,
        *,
        use_hybrid_search: bool = False,
    ) -> dict[str, Any]:
        """Execute the workflow and return the final report.

        Raises ReconciliationError if the graph fails or produces no report.
        """
        final_state = await self.run_full_state(
            invoice_id, file_path, use_hybrid_search=use_hybrid_search
        )
        report = final_state.get("final_report")
        if not report:
            raise ReconciliationError(
                "Workflow completed without producing a report",
                detail={"invoice_id": invoice_id},
            )
        _log.info(
            "reconciliation_completed", invoice_id=invoice_id, status=report.get("status")
        )
        return report

    async def run_full_state(
        self,
        invoice_id: str,
        file_path: str,
        *,
        use_hybrid_search: bool = False,
    ) -> InvoiceState:
        """Execute the workflow and return the complete final state.

        Used by the evaluation framework, which scores intermediate values
        (totals, discrepancy lists, business rules) in addition to the report.
        """
        initial: InvoiceState = {
            "invoice_id": invoice_id,
            "file_path": file_path,
            "use_hybrid_search": use_hybrid_search,
        }
        _log.info("reconciliation_started", invoice_id=invoice_id, file_path=file_path)
        try:
            return await self._graph.ainvoke(initial)
        except ReconciliationError:
            raise
        except Exception as exc:
            raise ReconciliationError(
                "Reconciliation workflow failed",
                detail={"invoice_id": invoice_id, "error": str(exc)},
            ) from exc
