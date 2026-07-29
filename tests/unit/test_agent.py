"""Unit tests: agent layer — tools (single source of truth), schemas, router,
orchestrator graph paths."""

from __future__ import annotations

import pytest

from ira.agent.orchestrator import NoopTracer, ReconciliationOrchestrator
from ira.agent.router import ToolRouter
from ira.agent.tools import (
    TOOL_NAMES,
    ReconciliationTools,
    compute_totals_and_vendor_stats,
    read_vendor_file,
    tool_registry,
    tool_schemas,
)
from ira.core.exceptions import IngestionError, ReconciliationError
from tests.conftest import VENDOR_TOTAL, FakeLLM, FakePostgres, FakeRuleRetriever


@pytest.fixture
def tools(vendor_xlsx) -> ReconciliationTools:
    db = FakePostgres()
    db.system_totals["INV-001"] = VENDOR_TOTAL
    db.missing["INV-MISS"] = [{"invoicenumber": "INV-MISS", "missing_count": 2}]
    db.failed["INV-001"] = [
        {"invoiceid": "INV-001", "invoicelinestatusmsg": "PAYMENT_FAILED", "failed_count": 1}
    ]
    return ReconciliationTools(db, FakeRuleRetriever())


class TestFileHelpers:
    def test_read_vendor_file_missing_raises(self):
        with pytest.raises(IngestionError, match="not found"):
            read_vendor_file("nope/never.xlsx")

    def test_read_vendor_file_requires_chargeamount(self, tmp_path):
        import pandas as pd

        path = tmp_path / "bad.xlsx"
        pd.DataFrame([{"Foo": 1}]).to_excel(path, index=False)
        with pytest.raises(IngestionError, match="ChargeAmount"):
            read_vendor_file(str(path))

    def test_totals_and_vendor_stats(self, vendor_xlsx):
        total, stats = compute_totals_and_vendor_stats(read_vendor_file(vendor_xlsx))
        assert total == pytest.approx(VENDOR_TOTAL)
        by_vendor = {s.vendor: s for s in stats}
        assert by_vendor["Vendor A"].parcel_count == 2
        assert by_vendor["Vendor B"].total_amount == pytest.approx(30.0)


class TestTools:
    def test_get_excel_total_is_read_only(self, tools, vendor_xlsx):
        """The v01 tuple bug and DB-insert side effect are both gone."""
        result = tools.get_excel_total(vendor_xlsx)
        assert result["excel_total"] == pytest.approx(VENDOR_TOTAL)
        assert len(result["vendor_stats"]) == 2
        assert tools._db.inserted_lines == []  # no silent persistence

    async def test_get_system_total(self, tools):
        result = await tools.get_system_total("INV-001")
        assert result["system_total"] == pytest.approx(VENDOR_TOTAL)

    def test_compare_totals_match_and_mismatch(self, tools):
        assert tools.compare_totals(100.0, 100.0)["status"] == "MATCH"
        assert tools.compare_totals(100.0, 90.0)["status"] == "MISMATCH"
        # tolerance parameter
        assert tools.compare_totals(100.0, 99.5, tolerance=1.0)["status"] == "MATCH"

    async def test_get_discrepancies_shapes(self, tools):
        result = await tools.get_discrepancies("INV-001")
        assert result["invoice_id"] == "INV-001"
        assert result["failed_invoicelines"][0]["statusMsg"] == "PAYMENT_FAILED"
        assert result["missing_tracking"] == []

    def test_suggest_business_rules_passes_hybrid_flag(self, tools):
        result = tools.suggest_business_rules(["PAYMENT_FAILED"], use_hybrid_search=True)
        assert result["rules"]
        assert tools._rules.calls[-1]["hybrid"] is True


class TestDerivedSchemas:
    def test_registry_covers_all_nine_tools(self, tools):
        registry = tool_registry(tools)
        assert set(registry) == set(TOOL_NAMES)
        assert len(TOOL_NAMES) == 9

    def test_schemas_derive_types_and_required(self, tools):
        schemas = {s["function"]["name"]: s["function"] for s in tool_schemas(tools)}
        excel = schemas["get_excel_total"]
        assert excel["parameters"]["properties"]["file_path"] == {"type": "string"}
        assert excel["parameters"]["required"] == ["file_path"]
        assert excel["description"]  # docstring-derived

        rules = schemas["suggest_business_rules"]
        assert rules["parameters"]["properties"]["status_messages"]["type"] == "array"
        assert "use_hybrid_search" not in rules["parameters"]["required"]  # has default

        compare = schemas["compare_totals"]
        assert compare["parameters"]["properties"]["excel_total"] == {"type": "number"}


class TestRouter:
    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            ToolRouter({"a": "desc"}, weights=(0.5, 0.5, 0.5))

    def test_top_k_cannot_exceed_classes(self):
        with pytest.raises(ValueError, match="top_k_rerank"):
            ToolRouter({"a": "desc"}, top_k_rerank=5)

    def test_for_tools_builds_from_schemas_without_loading_models(self, tools):
        router = ToolRouter.for_tools(tools)
        assert set(router.classes) == set(TOOL_NAMES)
        assert router.is_loaded is False  # lazy — nothing downloaded


class TestOrchestrator:
    @pytest.fixture
    def orchestrator_parts(self, vendor_xlsx):
        db = FakePostgres()
        retriever = FakeRuleRetriever()
        tools = ReconciliationTools(db, retriever)
        llm = FakeLLM([FakeLLM.text('{"issue": "missing lines"}')])
        return db, retriever, tools, llm

    async def test_match_fast_path_skips_llm(self, orchestrator_parts, vendor_xlsx):
        db, _retriever, tools, llm = orchestrator_parts
        db.system_totals["INV-001"] = VENDOR_TOTAL  # totals equal → MATCH

        orchestrator = ReconciliationOrchestrator(tools, llm, tracer=NoopTracer())
        report = await orchestrator.run("INV-001", vendor_xlsx)

        assert report["status"] == "MATCH"
        assert report["analysis"] == ""  # v01 crashed here (KeyError); v02 defaults
        assert report["issues"]["missing_tracking"] == 0
        assert len(report["vendor_stats"]) == 2
        assert llm.calls == []  # no LLM on the fast path

    async def test_mismatch_full_path_runs_analysis(self, orchestrator_parts, vendor_xlsx):
        db, retriever, tools, llm = orchestrator_parts
        db.system_totals["INV-001"] = VENDOR_TOTAL - 50  # → MISMATCH
        db.failed["INV-001"] = [
            {"invoiceid": "INV-001", "invoicelinestatusmsg": "REJECTED_X", "failed_count": 1}
        ]

        orchestrator = ReconciliationOrchestrator(tools, llm)
        report = await orchestrator.run("INV-001", vendor_xlsx)

        assert report["status"] == "MISMATCH"
        assert report["issues"]["failed_invoicelines"] == 1
        assert report["analysis"] == '{"issue": "missing lines"}'
        assert llm.calls  # analysis LLM invoked
        # retrieval used the failed-line status messages
        assert "REJECTED_X" in retriever.calls[-1]["queries"]

    async def test_failure_wrapped_in_reconciliation_error(self, orchestrator_parts):
        _db, _retriever, tools, llm = orchestrator_parts
        orchestrator = ReconciliationOrchestrator(tools, llm)
        with pytest.raises(ReconciliationError):
            await orchestrator.run("INV-001", "missing-file.xlsx")

    async def test_run_full_state_exposes_intermediates(self, orchestrator_parts, vendor_xlsx):
        db, _retriever, tools, llm = orchestrator_parts
        db.system_totals["INV-001"] = VENDOR_TOTAL
        orchestrator = ReconciliationOrchestrator(tools, llm)
        state = await orchestrator.run_full_state("INV-001", vendor_xlsx)
        assert state["excel_total"] == pytest.approx(VENDOR_TOTAL)
        assert "final_report" in state

    async def test_persist_callback_invoked_during_ingest(self, orchestrator_parts, vendor_xlsx):
        db, _retriever, tools, llm = orchestrator_parts
        db.system_totals["INV-001"] = VENDOR_TOTAL
        persisted: list[str] = []

        async def persist(file_path: str) -> int:
            persisted.append(file_path)
            return 3

        orchestrator = ReconciliationOrchestrator(
            tools, llm, persist_vendor_lines=persist
        )
        await orchestrator.run("INV-001", vendor_xlsx)
        assert persisted == [vendor_xlsx]  # explicit workflow step, not a tool side effect
