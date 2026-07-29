"""Shared fixtures: Protocol-based fakes and synthetic scenario data.

Design rules:
- Unit + adapter-free integration tests need ZERO running services; the
  default ``pytest`` run excludes the ``db`` and ``e2e`` markers (pyproject).
- The seeded invoice scenarios come from the SAME generator the evaluation
  ground truth uses (`evaluation/data/synthetic_generator.py`), so test
  assertions and eval metrics cannot drift apart.
"""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import pytest

from ira.adapters.llm.base import LLMResponse, LLMToolCall
from ira.core.settings import Settings
from ira.models.chat import Citation

# ---------------------------------------------------------------------------
# Settings (hermetic — never reads a .env file)
# ---------------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        supabase_url="http://fake.supabase",
        supabase_key="fake-key",
        local_storage_dir=str(tmp_path / "storage"),
        upload_dir=str(tmp_path / "uploads"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        summary_trigger_count=3,
        recent_window=1,
    )


# ---------------------------------------------------------------------------
# Fake adapters (duck-typed against the Protocols / adapter surfaces)
# ---------------------------------------------------------------------------


class FakeLLM:
    """LLMProvider fake with a scripted response queue."""

    provider_name = "fake"

    def __init__(self, responses: list[LLMResponse] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.fail_with: Exception | None = None

    @staticmethod
    def text(content: str) -> LLMResponse:
        return LLMResponse(content=content, model="fake-model")

    @staticmethod
    def tool_call(name: str, arguments: dict | None = None) -> LLMResponse:
        return LLMResponse(
            content=None,
            tool_calls=[LLMToolCall(name=name, arguments=arguments or {})],
            model="fake-model",
        )

    async def chat(self, messages, *, model=None, tools=None, max_tokens=None, **kwargs):
        self.calls.append(
            {"messages": list(messages), "model": model, "tools": tools}
        )
        if self.fail_with is not None:
            raise self.fail_with
        if self.responses:
            return self.responses.pop(0)
        return self.text("fake response")

    async def list_models(self):
        return ["fake-model"]


class FakePostgres:
    """PostgresAdapter surface used by tools/services, backed by dicts."""

    def __init__(self) -> None:
        self.system_totals: dict[str, float] = {}
        self.missing: dict[str, list[dict]] = {}
        self.duplicates: dict[str, list[dict]] = {}
        self.mismatched: dict[str, list[dict]] = {}
        self.failed: dict[str, list[dict]] = {}
        self.inserted_lines: list[dict] = []
        self.ping_ok = True

    async def ping(self) -> bool:
        return self.ping_ok

    async def get_system_total(self, invoice_id: str) -> float:
        return float(self.system_totals.get(invoice_id, 0.0))

    async def get_missing_tracking(self, invoice_id: str) -> list[dict]:
        return list(self.missing.get(invoice_id, []))

    async def get_duplicate_tracking(self, invoice_id: str) -> list[dict]:
        return list(self.duplicates.get(invoice_id, []))

    async def get_mismatched_invoicelines(self, invoice_id: str) -> list[dict]:
        return list(self.mismatched.get(invoice_id, []))

    async def get_failed_invoicelines(self, invoice_id: str) -> list[dict]:
        return list(self.failed.get(invoice_id, []))

    async def insert_vendor_invoice_lines(self, rows: list[dict]) -> int:
        self.inserted_lines.extend(rows)
        return len(rows)

    async def replace_vendor_invoice_lines(self, invoice_number: str, rows: list[dict]) -> int:
        self.inserted_lines = [
            row for row in self.inserted_lines
            if str(row.get("InvoiceNumber")) != invoice_number
        ]
        self.inserted_lines.extend(rows)
        return len(rows)

    async def close(self) -> None:  # pragma: no cover - lifecycle noop
        pass


class FakeChatDB:
    """SupabaseAdapter surface (sessions/messages/files), in memory."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {}
        self.messages: dict[str, list[dict]] = {}
        self.files: dict[str, list[dict]] = {}
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"id-{self._counter}"

    def create_session(self, model_preference="llama3.2", expires_hours=24,
                       current_invoice_id=None, metadata=None) -> dict:
        session_id = self._next_id()
        session = {
            "id": session_id,
            "model_preference": model_preference,
            "current_invoice_id": current_invoice_id,
            "metadata": metadata or {},
            "created_at": "2026-07-29T00:00:00Z",
            "expires_at": "2027-01-01T00:00:00Z",
        }
        self.sessions[session_id] = session
        self.messages[session_id] = []
        return session

    def get_session(self, session_id: str) -> dict | None:
        return self.sessions.get(session_id)

    def update_session(self, session_id: str, **fields) -> dict:
        session = self.sessions.get(session_id)
        if not session:
            return {}
        session.update(fields)
        return session

    def add_message(self, session_id, role, content, metadata=None) -> dict:
        message = {
            "id": self._next_id(),
            "session_id": session_id,
            "role": role,
            "content": content,
            "metadata": metadata or {},
            "created_at": "2026-07-29T00:00:00Z",
        }
        self.messages.setdefault(session_id, []).append(message)
        return message

    def add_summary_message(self, session_id, summary, metadata=None) -> dict:
        meta = {"is_summary": True, **(metadata or {})}
        return self.add_message(session_id, "system", f"[SUMMARY] {summary}", meta)

    def get_messages(self, session_id, limit=100, offset=0) -> list[dict]:
        return self.messages.get(session_id, [])[offset : offset + limit]

    def get_conversation_history(self, session_id, include_metadata=False) -> list[dict]:
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages.get(session_id, [])
        ]

    def delete_messages_by_ids(self, session_id, message_ids) -> None:
        self.messages[session_id] = [
            m for m in self.messages.get(session_id, []) if m["id"] not in message_ids
        ]

    def add_session_file(self, session_id, filename, file_path, file_size, mime_type) -> dict:
        record = {
            "id": self._next_id(),
            "session_id": session_id,
            "filename": filename,
            "file_path": file_path,
            "file_size": file_size,
            "mime_type": mime_type,
            "processing_status": "pending",
        }
        self.files.setdefault(session_id, []).append(record)
        return record

    def update_file_status(self, file_id, status) -> bool:
        for records in self.files.values():
            for record in records:
                if record["id"] == file_id:
                    record["processing_status"] = status
                    return True
        return False

    def get_session_files(self, session_id) -> list[dict]:
        return self.files.get(session_id, [])

    def insert(self, table, rows) -> list[dict]:
        return rows


class FakeBlobStorage:
    """BlobStorage Protocol fake backed by a dict."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], dict] = {}
        self.fail_uploads = False

    def upload_json_gz(self, container, blob_name, data) -> str:
        if self.fail_uploads:
            raise RuntimeError("storage down")
        self.blobs[(container, blob_name)] = data
        return blob_name

    def download_json_gz(self, container, blob_name) -> dict:
        return self.blobs[(container, blob_name)]


class FakeRuleRetriever:
    """BusinessRuleRetriever Protocol fake."""

    def __init__(self, rules: list[str] | None = None) -> None:
        self.rules = rules or ["Rule: escalate rejected lines to vendor ops."]
        self.calls: list[dict[str, Any]] = []

    def retrieve_rules(self, queries, *, n_results=5, hybrid=False) -> list[str]:
        self.calls.append({"queries": queries, "n_results": n_results, "hybrid": hybrid})
        return list(self.rules)


class FakeRag:
    """RagService surface used by DocumentService and ChatService citations."""

    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.sources: list[dict[str, Any]] = []
        self.citations = [
            Citation(source="rules.txt", chunk_index=0, text="A rule chunk.", relevance=88.0)
        ]

    def save_text_embeddings(self, text, source_name, collection_name=None, *,
                             base_metadata=None, **kwargs) -> int:
        chunks = max(1, len(text.split()) // 40)
        self.saved.append({"source": source_name, "chunks": chunks})
        self.sources.append({"source_file": source_name, "chunk_count": chunks})
        return chunks

    def list_sources(self, collection_name=None) -> list[dict[str, Any]]:
        return list(self.sources)

    def delete_by_source(self, source_file, collection_name=None) -> None:
        self.deleted.append(source_file)
        self.sources = [s for s in self.sources if s["source_file"] != source_file]

    def retrieve(self, query, collection_name=None, *, n_results=5, hybrid=False):
        return list(self.citations)

    def retrieve_rules(self, queries, *, n_results=5, hybrid=False) -> list[str]:
        return [c.text for c in self.citations]


# ---------------------------------------------------------------------------
# Vendor file fixtures
# ---------------------------------------------------------------------------

VENDOR_ROWS = [
    {"TrackingNumber": "TRK-1", "InvoiceNumber": "INV-001", "ChargeType": "FREIGHT",
     "ChargeAmount": 100.0, "VendorName": "Vendor A"},
    {"TrackingNumber": "TRK-2", "InvoiceNumber": "INV-001", "ChargeType": "TAX",
     "ChargeAmount": 25.5, "VendorName": "Vendor A"},
    {"TrackingNumber": "TRK-3", "InvoiceNumber": "INV-001", "ChargeType": "FUEL",
     "ChargeAmount": 30.0, "VendorName": "Vendor B"},
]
VENDOR_TOTAL = 155.5


@pytest.fixture
def vendor_xlsx(tmp_path) -> str:
    """A minimal valid vendor invoice file on disk."""
    path = tmp_path / "vendor_invoice.xlsx"
    pd.DataFrame(VENDOR_ROWS).to_excel(path, index=False)
    return str(path)


@pytest.fixture
def vendor_xlsx_bytes() -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame(VENDOR_ROWS).to_excel(buffer, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Shared synthetic scenarios (same source as evaluation ground truth)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def synthetic_cases() -> dict[str, tuple[dict, Any]]:
    """One deterministic case per scenario type, keyed by scenario name.

    Values are ``(case_data, ground_truth)`` where case_data has ``vendor``
    and ``system`` row lists — exactly what the evaluation framework scores.
    """
    from evaluation.data.synthetic_generator import SyntheticDataGenerator

    generator = SyntheticDataGenerator(random_seed=1234)
    test_data, ground_truths = generator.generate_test_suite(num_cases_per_type=1)
    return {
        truth.invoice_id.rsplit("_", 1)[0]: (case, truth)
        for case, truth in zip(test_data, ground_truths, strict=True)
    }
