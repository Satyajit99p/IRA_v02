"""End-to-end localhost smoke test — the <30s sanity gate.

Sequence (per the approved verification strategy):
1. ``GET /health`` — server up, database reachable.
2. Ensure a sample vendor ``.xlsx`` exists in ``tests/fixtures/`` (generated
   on first run if missing).
3. ``POST /api/v1/reconciliation/run`` against a seeded invoice ID — asserts
   the run succeeds, status is MATCH or MISMATCH, and vendor stats are present.
4. One chat round-trip: create session → send message. If chat persistence is
   unconfigured (503, local-only setup without Supabase), this step is
   reported as SKIPPED rather than failed — the reconciliation core is the
   hard gate.

Exits non-zero on any failure, so it doubles as a CI health check.

Usage::

    python scripts/smoke_test.py [--base-url http://localhost:8000] [--invoice-id INV-001]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
FIXTURE_XLSX = FIXTURE_DIR / "vendor_invoice_sample.xlsx"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


def _report(step: str, status: str, detail: str = "") -> None:
    print(f"[{status}] {step}" + (f" — {detail}" if detail else ""))


def ensure_fixture(invoice_id: str) -> Path:
    """Create a minimal valid vendor invoice file if the fixture is missing."""
    if FIXTURE_XLSX.exists():
        return FIXTURE_XLSX

    import pandas as pd

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {"TrackingNumber": "TRK-SMOKE-001", "InvoiceNumber": invoice_id,
             "ChargeType": "FREIGHT", "ChargeAmount": 120.50, "VendorName": "SmokeVendor A"},
            {"TrackingNumber": "TRK-SMOKE-002", "InvoiceNumber": invoice_id,
             "ChargeType": "TAX", "ChargeAmount": 9.75, "VendorName": "SmokeVendor A"},
            {"TrackingNumber": "TRK-SMOKE-003", "InvoiceNumber": invoice_id,
             "ChargeType": "FUEL_SURCHARGE", "ChargeAmount": 15.25, "VendorName": "SmokeVendor B"},
        ]
    )
    frame.to_excel(FIXTURE_XLSX, index=False)
    _report("fixture generation", PASS, str(FIXTURE_XLSX))
    return FIXTURE_XLSX


def check_health(client: httpx.Client) -> bool:
    response = client.get("/health")
    response.raise_for_status()
    body = response.json()
    ok = body.get("status") in {"healthy", "degraded"} and body.get("database") == "ok"
    _report("GET /health", PASS if ok else FAIL, str(body))
    return ok


def check_reconciliation(client: httpx.Client, invoice_id: str, fixture: Path) -> bool:
    with fixture.open("rb") as handle:
        response = client.post(
            "/api/v1/reconciliation/run",
            data={"invoice_id": invoice_id, "use_hybrid_search": "false"},
            files={
                "file": (
                    fixture.name,
                    handle,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
            timeout=120,
        )
    if response.status_code != 200:
        _report("POST /reconciliation/run", FAIL, f"HTTP {response.status_code}: {response.text[:200]}")
        return False
    body = response.json()
    if not body.get("success"):
        _report("POST /reconciliation/run", FAIL, f"success=False: {body.get('error')}")
        return False

    report = body.get("report") or {}
    status_ok = report.get("status") in {"MATCH", "MISMATCH"}
    stats_ok = isinstance(report.get("vendor_stats"), list) and len(report["vendor_stats"]) > 0
    _report(
        "POST /reconciliation/run",
        PASS if (status_ok and stats_ok) else FAIL,
        f"status={report.get('status')}, vendors={len(report.get('vendor_stats', []))}",
    )
    return status_ok and stats_ok


def check_chat_roundtrip(client: httpx.Client) -> bool | None:
    """Returns True/False for pass/fail, None for skipped (chat unconfigured)."""
    session_response = client.post("/api/v1/chat/sessions", json={})
    if session_response.status_code == 503:
        _report("chat round-trip", SKIP, "chat persistence unconfigured (SUPABASE_URL/KEY)")
        return None
    if session_response.status_code != 200:
        _report("chat session create", FAIL, f"HTTP {session_response.status_code}")
        return False
    session_id = session_response.json()["id"]

    message_response = client.post(
        f"/api/v1/chat/sessions/{session_id}/messages",
        json={"content": "What tools do you have for invoice reconciliation?"},
        timeout=120,
    )
    if message_response.status_code != 200:
        _report("chat message", FAIL, f"HTTP {message_response.status_code}")
        return False
    content = (message_response.json().get("message") or {}).get("content", "")
    ok = bool(content.strip())
    _report("chat round-trip", PASS if ok else FAIL, f"reply length={len(content)}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="IRA v02 localhost smoke test")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--invoice-id", default="INV-001", help="A seeded invoice ID")
    args = parser.parse_args()

    failures = 0
    with httpx.Client(base_url=args.base_url, timeout=30) as client:
        try:
            if not check_health(client):
                failures += 1
        except httpx.HTTPError as exc:
            _report("GET /health", FAIL, str(exc))
            return 1  # nothing else can work

        fixture = ensure_fixture(args.invoice_id)

        try:
            if not check_reconciliation(client, args.invoice_id, fixture):
                failures += 1
        except httpx.HTTPError as exc:
            _report("POST /reconciliation/run", FAIL, str(exc))
            failures += 1

        try:
            chat_result = check_chat_roundtrip(client)
            if chat_result is False:
                failures += 1
        except httpx.HTTPError as exc:
            _report("chat round-trip", FAIL, str(exc))
            failures += 1

    print(f"\nSmoke test {'PASSED' if failures == 0 else f'FAILED ({failures} failing step(s))'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
