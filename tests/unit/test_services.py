"""Unit tests: services layer with Protocol-based fakes (no external deps)."""

from __future__ import annotations

import pytest

from ira.agent.tools import ReconciliationTools
from ira.core.exceptions import IngestionError, SessionNotFoundError
from ira.models.chat import ProcessStepName
from ira.services.chat_service import ChatService
from ira.services.context_service import ContextService, estimate_tokens
from ira.services.document_service import DocumentService
from ira.services.ingestion_service import IngestionService
from ira.services.rag_service import RagService, distance_to_relevance
from tests.conftest import (
    VENDOR_TOTAL,
    FakeBlobStorage,
    FakeChatDB,
    FakeLLM,
    FakePostgres,
    FakeRag,
    FakeRuleRetriever,
)


class TestIngestionService:
    async def test_parse_excel_is_pure(self, vendor_xlsx):
        db = FakePostgres()
        service = IngestionService(db)
        total, stats = service.parse_excel(vendor_xlsx)
        assert total == pytest.approx(VENDOR_TOTAL)
        assert len(stats) == 2
        assert db.inserted_lines == []  # parsing never writes

    async def test_persist_is_explicit(self, vendor_xlsx):
        db = FakePostgres()
        service = IngestionService(db)
        lines = service.extract_invoice_lines(vendor_xlsx)
        await service.persist_invoice_lines(lines)
        assert len(db.inserted_lines) == 3

    def test_extract_enforces_column_contract(self, tmp_path):
        import pandas as pd

        path = tmp_path / "partial.xlsx"
        pd.DataFrame([{"ChargeAmount": 1.0}]).to_excel(path, index=False)
        service = IngestionService(FakePostgres())
        with pytest.raises(IngestionError) as excinfo:
            service.extract_invoice_lines(str(path))
        assert "TrackingNumber" in excinfo.value.detail["missing_columns"]

    async def test_ingest_file_persist_flag(self, vendor_xlsx):
        db = FakePostgres()
        service = IngestionService(db)
        await service.ingest_file(vendor_xlsx, persist=False)
        assert db.inserted_lines == []
        await service.ingest_file(vendor_xlsx, persist=True)
        assert len(db.inserted_lines) == 3

    async def test_replace_invoice_lines_is_idempotent(self, vendor_xlsx):
        db = FakePostgres()
        service = IngestionService(db)
        await service.replace_invoice_lines(vendor_xlsx)
        await service.replace_invoice_lines(vendor_xlsx)  # re-run must not duplicate
        assert len(db.inserted_lines) == 3

    def test_extract_whitelists_columns(self, tmp_path):
        import pandas as pd

        path = tmp_path / "extra.xlsx"
        pd.DataFrame(
            [{
                "TrackingNumber": "T", "InvoiceNumber": "I", "ChargeType": "C",
                "ChargeAmount": 1.0, "VendorName": "V",
                'Evil"; DROP TABLE x;--': "payload",  # arbitrary header
            }]
        ).to_excel(path, index=False)
        lines = IngestionService(FakePostgres()).extract_invoice_lines(str(path))
        assert set(lines[0]) == {
            "TrackingNumber", "InvoiceNumber", "ChargeType", "ChargeAmount", "VendorName",
        }


class TestRagChunking:
    """Pure chunking/relevance logic — no embedder is loaded."""

    @pytest.fixture
    def rag(self):
        return RagService(vectorstore=None, chunk_size=10, chunk_overlap=3)

    def test_respects_sentence_boundaries(self, rag):
        text = "One two three four five. Six seven eight nine ten. Eleven twelve."
        chunks = rag.chunk_text(text)
        # no chunk cuts mid-sentence: every chunk ends at a sentence end or
        # carries whole sentences
        assert all(chunks)
        joined = " ".join(chunks)
        assert "five." in joined and "ten." in joined

    def test_paragraphs_never_merge(self, rag):
        text = "Alpha beta gamma.\n\nDelta epsilon zeta."
        chunks = rag.chunk_text(text, chunk_size=50)
        assert len(chunks) == 2  # one per paragraph

    def test_hard_split_for_pathological_sentence(self, rag):
        text = " ".join(f"w{i}" for i in range(30))  # one 30-word "sentence"
        chunks = rag.chunk_text(text, chunk_size=10, chunk_overlap=2)
        assert len(chunks) > 1
        assert all(len(chunk.split()) <= 10 for chunk in chunks)

    def test_distance_to_relevance_bounds(self):
        assert distance_to_relevance(0.0) == 100.0
        assert 0 < distance_to_relevance(3.0) < 100
        assert distance_to_relevance(-1.0) == 100.0  # clamped


class TestContextService:
    @pytest.fixture
    def parts(self, settings):
        chat_db = FakeChatDB()
        storage = FakeBlobStorage()
        llm = FakeLLM([FakeLLM.text("Summary of the conversation.")])
        service = ContextService(chat_db, storage, llm, settings)
        return chat_db, storage, llm, service

    async def test_below_trigger_does_nothing(self, parts):
        chat_db, storage, _llm, service = parts
        session = chat_db.create_session()
        chat_db.add_message(session["id"], "user", "hello")
        assert await service.maybe_archive_and_summarize(session["id"], "m") is None
        assert storage.blobs == {}

    async def test_archives_summarizes_and_replaces(self, parts, settings):
        chat_db, storage, _llm, service = parts
        session = chat_db.create_session()
        for i in range(5):  # > summary_trigger_count (3)
            chat_db.add_message(session["id"], "user", f"message {i}")

        blob_name = await service.maybe_archive_and_summarize(session["id"], "m")

        assert blob_name is not None
        archived = storage.blobs[(settings.archive_container, blob_name)]
        assert archived["covers_message_count"] == 4  # 5 - recent_window(1)

        remaining = chat_db.get_messages(session["id"])
        assert len(remaining) == 2  # 1 recent + 1 summary
        summary = [m for m in remaining if m["metadata"].get("is_summary")]
        assert summary and summary[0]["content"].startswith("[SUMMARY]")
        assert summary[0]["metadata"]["archive_blob"] == blob_name

    async def test_best_effort_on_storage_failure(self, parts):
        chat_db, storage, _llm, service = parts
        storage.fail_uploads = True
        session = chat_db.create_session()
        for i in range(5):
            chat_db.add_message(session["id"], "user", f"message {i}")

        assert await service.maybe_archive_and_summarize(session["id"], "m") is None
        assert len(chat_db.get_messages(session["id"])) == 5  # untouched

    async def test_summary_fallback_when_llm_fails(self, parts):
        from ira.core.exceptions import LLMProviderError

        _chat_db, _storage, llm, service = parts
        llm.responses = []
        llm.fail_with = LLMProviderError("down", provider="fake")
        summary = await service.generate_summary(
            [{"role": "user", "content": "hi"}], "model"
        )
        assert "archived to blob storage" in summary

    def test_token_mode_trigger(self, settings):
        settings_tokens = settings.model_copy(
            update={"context_trigger_mode": "tokens", "context_token_budget": 5}
        )
        service = ContextService(FakeChatDB(), FakeBlobStorage(), FakeLLM(), settings_tokens)
        long_messages = [{"content": "word " * 100}]
        assert estimate_tokens(long_messages) > 5
        assert service._should_summarize(long_messages) is True
        assert service._should_summarize([{"content": "hi"}]) is False


class TestDocumentService:
    def test_txt_roundtrip(self):
        rag = FakeRag()
        service = DocumentService(rag)
        result = service.process_document(b"Rule one. Rule two. " * 30, "rules.txt")
        assert result.document.document_type.value == "txt"
        assert result.chunks_embedded >= 1
        assert rag.saved[0]["source"] == "rules.txt"

    def test_latin1_fallback(self):
        service = DocumentService(FakeRag())
        content = "règle numéro un".encode("latin-1")
        result = service.process_document(content, "regles.txt")
        assert result.chunks_embedded >= 1

    def test_unsupported_type_rejected(self):
        from ira.core.exceptions import DocumentProcessingError

        service = DocumentService(FakeRag())
        with pytest.raises(DocumentProcessingError, match="Unsupported"):
            service.process_document(b"x", "image.png")

    def test_empty_text_rejected(self):
        from ira.core.exceptions import DocumentProcessingError

        service = DocumentService(FakeRag())
        with pytest.raises(DocumentProcessingError, match="No text content"):
            service.process_document(b"   ", "empty.txt")

    def test_batch_collects_failures(self):
        service = DocumentService(FakeRag())
        results = service.process_documents(
            [(b"Valid text content here.", "good.txt"), (b"x", "bad.png")]
        )
        assert results["success_count"] == 1
        assert results["failure_count"] == 1


class TestChatService:
    @pytest.fixture
    def parts(self, settings, vendor_xlsx):
        chat_db = FakeChatDB()
        db = FakePostgres()
        db.system_totals["INV-001"] = VENDOR_TOTAL
        tools = ReconciliationTools(db, FakeRuleRetriever())
        llm = FakeLLM()
        context = ContextService(chat_db, FakeBlobStorage(), FakeLLM(), settings)
        service = ChatService(chat_db, tools, llm, context, settings, rag=FakeRag())
        session = chat_db.create_session()
        return chat_db, llm, service, session

    async def test_unknown_session_raises(self, parts):
        _chat_db, _llm, service, _session = parts
        with pytest.raises(SessionNotFoundError):
            await service.process_message("nope", "hello")

    async def test_plain_text_turn(self, parts):
        chat_db, llm, service, session = parts
        llm.responses = [FakeLLM.text("Hi, I can reconcile invoices.")]

        response = await service.process_message(session["id"], "What can you do?")

        assert response.message.content == "Hi, I can reconcile invoices."
        assert response.tool_calls == []
        step_names = [step.step for step in response.process_steps]
        assert ProcessStepName.QUERY_ANALYSIS in step_names
        assert ProcessStepName.TOOL_EXECUTION in step_names
        # both turn sides persisted
        roles = [m["role"] for m in chat_db.get_messages(session["id"])]
        assert roles.count("user") == 1 and roles.count("assistant") == 1

    async def test_tool_loop_executes_and_reports(self, parts):
        _chat_db, llm, service, session = parts
        llm.responses = [
            FakeLLM.tool_call("get_system_total", {"invoice_id": "INV-001"}),
            FakeLLM.text("The system total is 155.5."),
        ]

        response = await service.process_message(session["id"], "Total for INV-001?")

        assert [c.name for c in response.tool_calls] == ["get_system_total"]
        assert response.tool_calls[0].result["system_total"] == pytest.approx(VENDOR_TOTAL)
        assert response.tool_calls[0].error is None
        assert response.message.content == "The system total is 155.5."

    async def test_unknown_tool_becomes_error_data(self, parts):
        _chat_db, llm, service, session = parts
        llm.responses = [
            FakeLLM.tool_call("not_a_tool", {}),
            FakeLLM.text("done"),
        ]
        response = await service.process_message(session["id"], "go")
        assert response.tool_calls[0].error == "Unknown tool: not_a_tool"

    async def test_citations_attached_for_rule_queries(self, parts):
        _chat_db, llm, service, session = parts
        llm.responses = [
            FakeLLM.tool_call("suggest_business_rules", {"status_messages": ["X"]}),
            FakeLLM.text("Per the rules..."),
        ]
        response = await service.process_message(session["id"], "which rules apply?")
        assert response.citations
        assert response.citations[0].relevance == 88.0

    async def test_degrades_to_friendly_error(self, parts):
        from ira.core.exceptions import LLMProviderError

        chat_db, llm, service, session = parts
        llm.fail_with = LLMProviderError("provider down", provider="fake")

        response = await service.process_message(session["id"], "hello")

        assert "technical difficulties" in response.message.content
        stored = chat_db.get_messages(session["id"])
        assert any("technical difficulties" in m["content"] for m in stored)
