"""Integration tests: every API route, in-process via httpx ASGITransport.

No external services: the app's DI container is replaced with fakes before
requests (ASGITransport does not run the lifespan, so no real adapters are
ever constructed). Because adapters are injected at the container boundary,
no monkeypatching is needed.
"""

from __future__ import annotations

import httpx
import pytest

from ira.agent.orchestrator import ReconciliationOrchestrator
from ira.agent.tools import ReconciliationTools
from ira.api.app import create_app
from ira.api.deps import Container
from ira.services.chat_service import ChatService
from ira.services.context_service import ContextService
from ira.services.document_service import DocumentService
from ira.services.ingestion_service import IngestionService
from ira.services.reconciliation_service import ReconciliationService
from tests.conftest import (
    VENDOR_TOTAL,
    FakeBlobStorage,
    FakeChatDB,
    FakeLLM,
    FakePostgres,
    FakeRag,
    FakeRuleRetriever,
)


@pytest.fixture
def fakes(settings):
    """Full fake dependency set, exposed for per-test tweaking."""
    db = FakePostgres()
    db.system_totals["INV-001"] = VENDOR_TOTAL
    chat_db = FakeChatDB()
    llm = FakeLLM()
    rag = FakeRag()
    tools = ReconciliationTools(db, FakeRuleRetriever())
    orchestrator = ReconciliationOrchestrator(tools, llm)
    context = ContextService(chat_db, FakeBlobStorage(), FakeLLM(), settings)
    chat_service = ChatService(chat_db, tools, llm, context, settings, rag=rag)
    return {
        "settings": settings,
        "db": db,
        "chat_db": chat_db,
        "llm": llm,
        "rag": rag,
        "container": Container(
            settings=settings,
            db=db,
            chat_db=chat_db,
            llm_providers={"ollama": llm},
            chat_service=chat_service,
            reconciliation_service=ReconciliationService(orchestrator),
            document_service=DocumentService(rag),
            ingestion_service=IngestionService(db),
        ),
    }


@pytest.fixture
async def client(fakes):
    app = create_app(fakes["settings"])
    app.state.container = fakes["container"]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


async def test_health(client, fakes):
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["database"] == "ok"


async def test_health_degraded_when_db_down(client, fakes):
    fakes["db"].ping_ok = False
    response = await client.get("/health")
    assert response.json()["status"] == "degraded"


# ---------------------------------------------------------------------------
# Chat routes
# ---------------------------------------------------------------------------


async def test_session_crud(client):
    created = await client.post("/api/v1/chat/sessions", json={"model_preference": "m1"})
    assert created.status_code == 200
    session_id = created.json()["id"]

    fetched = await client.get(f"/api/v1/chat/sessions/{session_id}")
    assert fetched.status_code == 200
    assert fetched.json()["model_preference"] == "m1"

    updated = await client.put(
        f"/api/v1/chat/sessions/{session_id}", json={"current_invoice_id": "INV-9"}
    )
    assert updated.status_code == 200
    assert updated.json()["current_invoice_id"] == "INV-9"

    missing = await client.get("/api/v1/chat/sessions/nope")
    assert missing.status_code == 404

    empty_update = await client.put(f"/api/v1/chat/sessions/{session_id}", json={})
    assert empty_update.status_code == 400


async def test_send_message_returns_chat_response(client, fakes):
    fakes["llm"].responses = [FakeLLM.text("Hello from the assistant.")]
    session = (await client.post("/api/v1/chat/sessions", json={})).json()

    response = await client.post(
        f"/api/v1/chat/sessions/{session['id']}/messages",
        json={"content": "hello"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"]["content"] == "Hello from the assistant."
    assert body["message"]["role"] == "assistant"
    assert isinstance(body["process_steps"], list) and body["process_steps"]
    assert body["processing_time_ms"] >= 0

    listing = await client.get(f"/api/v1/chat/sessions/{session['id']}/messages")
    assert listing.status_code == 200
    assert len(listing.json()) == 2  # user + assistant


async def test_send_message_unknown_session_404(client):
    response = await client.post(
        "/api/v1/chat/sessions/ghost/messages", json={"content": "hi"}
    )
    assert response.status_code == 404


async def test_chat_unconfigured_returns_503(client, fakes):
    fakes["container"].chat_db = None
    fakes["container"].chat_service = None
    response = await client.post("/api/v1/chat/sessions", json={})
    assert response.status_code == 503


# ---------------------------------------------------------------------------
# Files routes
# ---------------------------------------------------------------------------


async def test_file_upload_and_list(client, vendor_xlsx_bytes):
    session = (await client.post("/api/v1/chat/sessions", json={})).json()

    upload = await client.post(
        f"/api/v1/files/upload/{session['id']}",
        files={"file": ("invoice.xlsx", vendor_xlsx_bytes, "application/octet-stream")},
    )
    assert upload.status_code == 200
    assert upload.json()["processing_status"] == "processed"

    listing = await client.get(f"/api/v1/files/{session['id']}")
    assert listing.status_code == 200
    assert listing.json()[0]["filename"] == "invoice.xlsx"


async def test_file_upload_rejects_bad_extension_and_empty(client, vendor_xlsx_bytes):
    session = (await client.post("/api/v1/chat/sessions", json={})).json()

    bad_ext = await client.post(
        f"/api/v1/files/upload/{session['id']}",
        files={"file": ("malware.exe", b"xx", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty = await client.post(
        f"/api/v1/files/upload/{session['id']}",
        files={"file": ("empty.xlsx", b"", "application/octet-stream")},
    )
    assert empty.status_code == 400

    no_session = await client.post(
        "/api/v1/files/upload/ghost",
        files={"file": ("x.xlsx", vendor_xlsx_bytes, "application/octet-stream")},
    )
    assert no_session.status_code == 404


# ---------------------------------------------------------------------------
# Models routes
# ---------------------------------------------------------------------------


async def test_models_list_and_health(client):
    listing = await client.get("/api/v1/models")
    assert listing.status_code == 200
    assert listing.json()["models"]["ollama"] == ["fake-model"]

    health = await client.get("/api/v1/models/health")
    assert health.status_code == 200
    assert health.json()["providers"]["ollama"] is True


async def test_model_select(client):
    session = (await client.post("/api/v1/chat/sessions", json={})).json()

    ok = await client.post(
        f"/api/v1/models/select/{session['id']}",
        json={"model_name": "fake-model", "provider": "ollama"},
    )
    assert ok.status_code == 200
    assert ok.json()["model_preference"] == "fake-model"

    bad_provider = await client.post(
        f"/api/v1/models/select/{session['id']}",
        json={"model_name": "x", "provider": "unknown"},
    )
    assert bad_provider.status_code == 400


# ---------------------------------------------------------------------------
# Reconciliation route
# ---------------------------------------------------------------------------


async def test_reconciliation_run_match(client, fakes, vendor_xlsx_bytes):
    response = await client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": "INV-001", "use_hybrid_search": "false"},
        files={"file": ("invoice.xlsx", vendor_xlsx_bytes, "application/octet-stream")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    report = body["report"]
    assert report["status"] == "MATCH"
    assert report["summary"]["excel_total"] == pytest.approx(VENDOR_TOTAL)
    assert len(report["vendor_stats"]) == 2  # vendor-stats feature intact
    assert body["processing_time_ms"] >= 0


async def test_reconciliation_run_mismatch(client, fakes, vendor_xlsx_bytes):
    fakes["db"].system_totals["INV-001"] = 1.0
    fakes["llm"].responses = [FakeLLM.text("analysis text")]

    response = await client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": "INV-001"},
        files={"file": ("invoice.xlsx", vendor_xlsx_bytes, "application/octet-stream")},
    )

    body = response.json()
    assert body["success"] is True
    assert body["report"]["status"] == "MISMATCH"
    assert body["report"]["analysis"] == "analysis text"


async def test_reconciliation_validation(client, vendor_xlsx_bytes):
    blank_id = await client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": "   "},
        files={"file": ("invoice.xlsx", vendor_xlsx_bytes, "application/octet-stream")},
    )
    assert blank_id.status_code == 400

    empty_file = await client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": "INV-001"},
        files={"file": ("invoice.xlsx", b"", "application/octet-stream")},
    )
    assert empty_file.status_code == 400

    bad_type = await client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": "INV-001"},
        files={"file": ("invoice.pdf", b"pdfdata", "application/pdf")},
    )
    # unsupported extension surfaces as a failed envelope, not a 500
    assert bad_type.status_code == 200
    assert bad_type.json()["success"] is False


# ---------------------------------------------------------------------------
# Documents routes
# ---------------------------------------------------------------------------


async def test_document_upload_list_delete(client, fakes):
    upload = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("rules.txt", b"Rule one applies. " * 50, "text/plain")},
    )
    assert upload.status_code == 200
    body = upload.json()
    assert body["document"]["filename"] == "rules.txt"
    assert body["chunks_embedded"] >= 1

    listing = await client.get("/api/v1/documents")
    assert listing.status_code == 200
    assert listing.json()[0]["source_file"] == "rules.txt"

    deleted = await client.delete("/api/v1/documents/rules.txt")
    assert deleted.status_code == 200
    assert (await client.get("/api/v1/documents")).json() == []


async def test_document_upload_rejects_unsupported(client):
    response = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("image.png", b"\x89PNG", "image/png")},
    )
    assert response.status_code == 400
