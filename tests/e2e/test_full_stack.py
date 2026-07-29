"""End-to-end tests against a LIVE localhost stack. Opt-in: ``pytest -m e2e``.

Prerequisites:
- ``docker compose -f docker-compose.dev.yml up -d`` (Postgres + migrations)
- ``python scripts/seed_db.py`` (generated seed applied)
- ``python scripts/run_server.py`` (API on :8000)
- Ollama running with the default model pulled

Configure the target with the E2E_BASE_URL env var (default localhost:8000).
"""

from __future__ import annotations

import io
import os

import httpx
import pandas as pd
import pytest

pytestmark = pytest.mark.e2e

BASE_URL = os.getenv("E2E_BASE_URL", "http://localhost:8000")


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=BASE_URL, timeout=180) as http_client:
        yield http_client


def _vendor_file_bytes(case: dict) -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame(case["vendor"]).to_excel(buffer, index=False)
    return buffer.getvalue()


def test_health_live(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "ok"


def test_reconciliation_end_to_end(client, synthetic_cases):
    """Real orchestrator + real DB + real Ollama on a generated scenario.

    Note: the live DB is seeded by scripts/seed_db.py with the default
    generator seed; this test re-generates the same vendor file locally and
    reconciles the seeded ``perfect_match_001`` invoice.
    """
    from evaluation.data.synthetic_generator import (
        DEFAULT_RANDOM_SEED,
        SyntheticDataGenerator,
    )

    generator = SyntheticDataGenerator(random_seed=DEFAULT_RANDOM_SEED)
    test_data, ground_truths = generator.generate_test_suite(num_cases_per_type=1)
    case, truth = next(
        (case, gt)
        for case, gt in zip(test_data, ground_truths, strict=True)
        if gt.invoice_id.startswith("perfect_match")
    )

    response = client.post(
        "/api/v1/reconciliation/run",
        data={"invoice_id": truth.invoice_id, "use_hybrid_search": "false"},
        files={
            "file": (
                "vendor.xlsx",
                _vendor_file_bytes(case),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True, body.get("error")

    report = body["report"]
    assert report["status"] in {"MATCH", "MISMATCH"}
    assert report["summary"]["excel_total"] == pytest.approx(
        truth.expected_excel_total, rel=1e-4
    )
    assert isinstance(report["vendor_stats"], list) and report["vendor_stats"]


def test_chat_round_trip_live(client):
    """One real chat turn; skipped when chat persistence is unconfigured."""
    session_response = client.post("/api/v1/chat/sessions", json={})
    if session_response.status_code == 503:
        pytest.skip("Chat persistence unconfigured (SUPABASE_URL/KEY not set)")
    assert session_response.status_code == 200
    session_id = session_response.json()["id"]

    message_response = client.post(
        f"/api/v1/chat/sessions/{session_id}/messages",
        json={"content": "What reconciliation tools do you have?"},
    )
    assert message_response.status_code == 200
    body = message_response.json()
    assert body["message"]["content"].strip()
    assert body["processing_time_ms"] > 0
