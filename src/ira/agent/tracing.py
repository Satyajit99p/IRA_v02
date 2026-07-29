"""LangSmith tracing — injected into the orchestrator, not baked into a copy.

Port of v01 `evaluation/tracing.py` (`LangSmithTracer` + `DummyTracer`).
v02 changes:

- Conforms to :class:`~ira.agent.orchestrator.TracerProtocol`, so the tracer
  is passed to the single ``ReconciliationOrchestrator`` instead of living in
  a duplicated ``langgraph_orchestrator_traced.py``.
- Configuration is injected from :class:`~ira.core.settings.Settings`
  (v01 pulled a module-level ``evaluation.config`` global and instantiated a
  singleton at import time).
- Decorators support **async** node functions (v02 orchestrator nodes are a
  mix of sync and async; v01 only wrapped sync functions).
- Graceful degradation is a factory decision: :func:`tracer_from_settings`
  returns a :class:`NoopTracer` when LangSmith is unconfigured or unavailable.
- Evaluation-run logging (``log_evaluation_run`` / ``create_evaluation_session``)
  is not ported here — that is the ``evaluation/`` package's concern.
"""

from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Callable
from typing import Any

import structlog

from ira.agent.orchestrator import NoopTracer, TracerProtocol
from ira.core.settings import Settings

_log = structlog.get_logger(__name__)

# v01 name kept as an alias for familiarity.
DummyTracer = NoopTracer

DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"


class LangSmithTracer:
    """LangSmith-backed implementation of the orchestrator's TracerProtocol."""

    def __init__(
        self,
        api_key: str,
        project: str,
        *,
        endpoint: str = DEFAULT_LANGSMITH_ENDPOINT,
    ) -> None:
        self._api_key = api_key
        self._project = project
        self._endpoint = endpoint
        self.client: Any = None
        self.enabled = bool(api_key)
        self._setup()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        """Initialize the LangSmith client and LangChain env integration."""
        if not self.enabled:
            return

        # LangChain/LangGraph auto-tracing reads these environment variables.
        os.environ["LANGCHAIN_API_KEY"] = self._api_key
        os.environ["LANGCHAIN_PROJECT"] = self._project
        os.environ["LANGCHAIN_ENDPOINT"] = self._endpoint
        os.environ["LANGCHAIN_TRACING_V2"] = "true"

        try:
            from langsmith import Client

            self.client = Client(api_url=self._endpoint, api_key=self._api_key)
            if self._test_connection():
                _log.info(
                    "langsmith_tracing_initialized",
                    project=self._project,
                    dashboard=self.get_project_url(),
                )
            else:
                _log.warning("langsmith_connection_test_failed_tracing_disabled")
                self.enabled = False
        except Exception as exc:
            _log.warning("langsmith_client_init_failed", error=str(exc))
            self.enabled = False

    def _test_connection(self) -> bool:
        """Validate API key and project access."""
        if not self.client:
            return False
        try:
            list(self.client.list_runs(project_name=self._project, limit=1))
            return True
        except Exception as exc:
            _log.warning("langsmith_connection_test_error", error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Decorators (TracerProtocol)
    # ------------------------------------------------------------------

    def trace_function(
        self, name: str | None = None, **trace_kwargs: Any
    ) -> Callable[[Callable], Callable]:
        """Trace any function (sync or async) as a LangSmith run."""

        def decorator(func: Callable) -> Callable:
            if not self.enabled:
                return func

            from langsmith import traceable

            traced = traceable(name=name or func.__name__, **trace_kwargs)

            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                @traced
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    result = await func(*args, **kwargs)
                    self._attach_node_metadata(func, args, result)
                    return result

                return async_wrapper

            @functools.wraps(func)
            @traced
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = func(*args, **kwargs)
                self._attach_node_metadata(func, args, result)
                return result

            return wrapper

        return decorator

    def trace_langgraph_node(self, node_name: str) -> Callable[[Callable], Callable]:
        """Decorator for LangGraph nodes."""
        return self.trace_function(
            name=f"langgraph_node_{node_name}",
            tags=["langgraph", "invoice_reconciliation", node_name],
        )

    def trace_llm_call(self, model_name: str) -> Callable[[Callable], Callable]:
        """Decorator for LLM calls."""
        return self.trace_function(
            name=f"llm_call_{model_name}", tags=["llm", "inference", model_name]
        )

    def trace_retrieval(self, retrieval_type: str) -> Callable[[Callable], Callable]:
        """Decorator for retrieval operations."""
        return self.trace_function(
            name=f"retrieval_{retrieval_type}", tags=["retrieval", "rag", retrieval_type]
        )

    # ------------------------------------------------------------------
    # Node metadata (v01 behaviour, adapted to v02 state types)
    # ------------------------------------------------------------------

    def _attach_node_metadata(self, func: Callable, args: tuple, result: Any) -> None:
        """Best-effort extraction of reconciliation metadata for LangGraph nodes."""
        state = next(
            (arg for arg in args if isinstance(arg, dict) and "invoice_id" in arg), None
        )
        if state is None or not isinstance(result, dict):
            return
        try:
            metadata = self._extract_node_metadata(func.__name__, state, result)
            structlog.contextvars.bind_contextvars(**{
                f"trace_{key}": value for key, value in metadata.items()
            })
        except Exception as exc:  # metadata must never break the node
            _log.debug("trace_metadata_extraction_failed", error=str(exc))

    @staticmethod
    def _extract_node_metadata(
        func_name: str, input_state: dict[str, Any], output_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Per-node metadata (v01 logic; node method names are `_`-prefixed in v02)."""
        node = func_name.lstrip("_")
        metadata: dict[str, Any] = {
            "invoice_id": input_state.get("invoice_id", "unknown"),
            "node_name": node,
        }

        if node == "ingest_excel":
            metadata.update(
                excel_total=output_state.get("excel_total"),
                file_path=input_state.get("file_path"),
            )
        elif node == "compute_totals":
            metadata.update(
                system_total=output_state.get("system_total"),
                excel_total=input_state.get("excel_total"),
            )
        elif node == "check_mismatch":
            excel_total = input_state.get("excel_total", 0)
            system_total = input_state.get("system_total", 0)
            metadata.update(
                status=output_state.get("status"),
                difference=abs(excel_total - system_total),
                match_result=output_state.get("status") == "MATCH",
            )
        elif node == "retrieve_rules":
            # v02: business_rules is list[str] (v01 split a joined string).
            metadata.update(
                failed_invoices_count=len(input_state.get("failed_invoicelines", [])),
                rules_retrieved=len(output_state.get("business_rules", [])),
            )
        elif node == "llm_analysis":
            total_discrepancies = (
                len(input_state.get("missing_tracking", []))
                + len(input_state.get("duplicate_tracking", []))
                + len(input_state.get("mismatched_invoicelines", []))
                + len(input_state.get("failed_invoicelines", []))
            )
            metadata.update(
                total_discrepancies=total_discrepancies,
                has_analysis=bool(output_state.get("analysis")),
            )
        elif node == "generate_report":
            final_report = output_state.get("final_report", {})
            issues = final_report.get("issues", {})
            metadata.update(
                final_status=final_report.get("status"),
                total_issues=sum(issues.values()) if issues else 0,
                report_generated=bool(final_report),
            )
        return metadata

    # ------------------------------------------------------------------
    # Dashboard URLs
    # ------------------------------------------------------------------

    def get_project_url(self) -> str | None:
        """LangSmith project dashboard URL."""
        if not self.enabled:
            return None
        base_url = self._endpoint.replace("api.", "")
        return f"{base_url}/o/default/p/{self._project}"

    def get_run_url(self, run_id: str) -> str | None:
        """URL for a specific run."""
        if not self.enabled or not run_id:
            return None
        project_url = self.get_project_url()
        return f"{project_url}/r/{run_id}" if project_url else None


def tracer_from_settings(settings: Settings) -> TracerProtocol:
    """Build the configured tracer: LangSmith when credentials are present,
    otherwise the no-op fallback (v01: DummyTracer)."""
    if settings.langsmith_configured:
        tracer = LangSmithTracer(
            api_key=settings.langsmith_api_key, project=settings.langsmith_project
        )
        if tracer.enabled:
            return tracer
    return NoopTracer()
