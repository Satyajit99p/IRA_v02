"""Unit tests: core (settings, exceptions, retry) and pydantic models."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from ira.core.exceptions import (
    DatabaseError,
    IngestionError,
    IRAError,
    LLMProviderError,
    ReconciliationError,
    StorageError,
)
from ira.core.retry import OLLAMA_RETRYABLE, make_llm_retry
from ira.core.settings import Settings
from ira.models.chat import ChatMessage, ChatResponse, Citation, MessageRole
from ira.models.invoice import (
    DiscrepancyCounts,
    InvoiceLine,
    ReconciliationReport,
    ReconciliationStatus,
    ReconciliationSummary,
    VendorStats,
)


class TestSettings:
    def test_defaults_are_local_first(self):
        settings = Settings(_env_file=None)
        assert settings.vectorstore == "local"
        assert settings.storage_backend == "local"
        assert settings.summary_trigger_count == 3
        assert settings.recent_window == 1
        assert settings.archive_container == "archived-chat-messages"

    def test_cors_origin_list_splits_and_strips(self):
        settings = Settings(_env_file=None, cors_origins="http://a.com , http://b.com")
        assert settings.cors_origin_list == ["http://a.com", "http://b.com"]

    def test_azure_backend_requires_connection_string(self):
        with pytest.raises(ValidationError, match="AZURE_STORAGE_CONNECTION_STRING"):
            Settings(_env_file=None, storage_backend="azure")

    def test_cloud_vectorstore_requires_credentials(self):
        with pytest.raises(ValidationError, match="CHROMA_API_KEY"):
            Settings(_env_file=None, vectorstore="cloud")

    def test_configured_flags(self):
        settings = Settings(_env_file=None, supabase_url="http://x", supabase_key="k")
        assert settings.supabase_configured
        assert not settings.openai_configured
        assert not settings.langsmith_configured


class TestExceptions:
    def test_hierarchy_roots_at_iraerror(self):
        for exc_type in (
            IngestionError, ReconciliationError, DatabaseError, StorageError,
        ):
            assert issubclass(exc_type, IRAError)

    def test_detail_dict_and_message(self):
        error = IngestionError("bad file", detail={"file": "x.xlsx"})
        assert error.message == "bad file"
        assert error.detail == {"file": "x.xlsx"}

    def test_llm_provider_error_carries_provider_and_model(self):
        error = LLMProviderError("boom", provider="ollama", model="llama3.2")
        assert error.provider == "ollama"
        assert error.model == "llama3.2"


class TestRetry:
    def test_retries_transient_then_succeeds(self):
        attempts = {"count": 0}

        @make_llm_retry(OLLAMA_RETRYABLE, max_attempts=3, backoff_min_seconds=0.01,
                        backoff_max_seconds=0.02)
        def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise httpx.ConnectError("refused")
            return "ok"

        assert flaky() == "ok"
        assert attempts["count"] == 3

    def test_non_retryable_raises_immediately(self):
        attempts = {"count": 0}

        @make_llm_retry(OLLAMA_RETRYABLE, max_attempts=3)
        def broken():
            attempts["count"] += 1
            raise ValueError("config error")

        with pytest.raises(ValueError):
            broken()
        assert attempts["count"] == 1

    def test_reraises_after_max_attempts(self):
        @make_llm_retry(OLLAMA_RETRYABLE, max_attempts=2, backoff_min_seconds=0.01,
                        backoff_max_seconds=0.02)
        def always_down():
            raise httpx.ConnectError("refused")

        with pytest.raises(httpx.ConnectError):
            always_down()

    async def test_wraps_async_callables(self):
        attempts = {"count": 0}

        @make_llm_retry(OLLAMA_RETRYABLE, max_attempts=2, backoff_min_seconds=0.01,
                        backoff_max_seconds=0.02)
        async def flaky_async():
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise httpx.ConnectError("refused")
            return "ok"

        assert await flaky_async() == "ok"


class TestInvoiceModels:
    def test_invoice_line_validates(self):
        line = InvoiceLine(
            tracking_number=" TRK-1 ", invoice_number="INV-1",
            charge_amount=10.0, vendor_name="Acme",
        )
        assert line.tracking_number == "TRK-1"  # stripped

    def test_invoice_line_rejects_negative_amount(self):
        with pytest.raises(ValidationError):
            InvoiceLine(
                tracking_number="T", invoice_number="I",
                charge_amount=-1.0, vendor_name="V",
            )

    def test_invoice_line_rejects_blank_identifiers(self):
        with pytest.raises(ValidationError):
            InvoiceLine(
                tracking_number="   ", invoice_number="I",
                charge_amount=1.0, vendor_name="V",
            )

    def test_vendor_stats_rejects_negative_counts(self):
        with pytest.raises(ValidationError):
            VendorStats(vendor="V", parcel_count=-1, total_amount=0)

    def test_discrepancy_counts_total(self):
        counts = DiscrepancyCounts(
            missing_tracking=1, duplicate_tracking=2,
            mismatched_invoicelines=3, failed_invoicelines=4,
        )
        assert counts.total == 10

    def test_report_composes(self):
        report = ReconciliationReport(
            invoice_id="INV-1",
            status=ReconciliationStatus.MATCH,
            summary=ReconciliationSummary(excel_total=10, system_total=10, difference=0),
        )
        assert report.counts.total == 0
        assert report.vendor_stats == []


class TestChatModels:
    def test_citation_relevance_bounds(self):
        Citation(source="a.pdf", chunk_index=0, text="x", relevance=0)
        Citation(source="a.pdf", chunk_index=0, text="x", relevance=100)
        with pytest.raises(ValidationError):
            Citation(source="a.pdf", chunk_index=0, text="x", relevance=101)

    def test_chat_response_composition(self):
        message = ChatMessage(
            id="1", session_id="s", role=MessageRole.ASSISTANT, content="hello",
        )
        response = ChatResponse(message=message, model_used="m")
        assert response.tool_calls == []
        assert response.citations == []
