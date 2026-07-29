"""Integration tests against the dockerised Postgres (docker-compose.dev.yml).

Run explicitly with: ``pytest -m db``
Excluded from the default run — requires ``docker compose -f
docker-compose.dev.yml up -d`` (which auto-applies migrations/).

Each scenario is seeded from the SAME synthetic generator that produces the
evaluation ground truth, so the reconciliation queries are asserted against
exactly the data the eval metrics use.
"""

from __future__ import annotations

import pytest

from ira.adapters.db.postgres import PostgresAdapter
from ira.core.settings import Settings

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def db_settings() -> Settings:
    return Settings(_env_file=None)  # DATABASE_URL default → local docker Postgres


@pytest.fixture
async def db(db_settings):
    adapter = await PostgresAdapter.connect(db_settings.database_url, min_size=1, max_size=2)
    yield adapter
    await adapter.close()


async def _seed_scenario(db: PostgresAdapter, case: dict, truth) -> None:
    """Load one generated scenario into both tables (truncating first)."""
    async with db._pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE invoiceline, vendorinvoiceline;")
        for row in case["system"]:
            await conn.execute(
                "INSERT INTO invoiceline (invoiceid, trackingnumber, invoicelinestatus, "
                "invoicelinestatusmsg, chargetype, chargeamount) VALUES ($1,$2,$3,$4,$5,$6);",
                row["invoiceid"], row["trackingnumber"], row["invoicelinestatus"],
                row["invoicelinestatusmsg"], row["chargetype"], row["chargeamount"],
            )
    await db.insert_vendor_invoice_lines(case["vendor"])


async def test_ping(db):
    assert await db.ping() is True


async def test_perfect_match_scenario(db, synthetic_cases):
    case, truth = synthetic_cases["perfect_match"]
    await _seed_scenario(db, case, truth)

    total = await db.get_system_total(truth.invoice_id)
    assert total == pytest.approx(truth.expected_system_total, rel=1e-4)

    assert await db.get_missing_tracking(truth.invoice_id) == []
    assert await db.get_failed_invoicelines(truth.invoice_id) == []


async def test_missing_tracking_scenario(db, synthetic_cases):
    case, truth = synthetic_cases["missing_tracking"]
    await _seed_scenario(db, case, truth)

    total = await db.get_system_total(truth.invoice_id)
    assert total == pytest.approx(truth.expected_system_total, rel=1e-4)

    missing = await db.get_missing_tracking(truth.invoice_id)
    assert missing, "expected missing-tracking rows for this scenario"
    assert missing[0]["missing_count"] == truth.expected_discrepancies["missing_tracking"]


async def test_duplicate_entries_scenario(db, synthetic_cases):
    case, truth = synthetic_cases["duplicate_entries"]
    await _seed_scenario(db, case, truth)

    duplicates = await db.get_duplicate_tracking(truth.invoice_id)
    assert duplicates, "expected duplicate rows for this scenario"
    assert all(row["duplicate_count"] > 1 for row in duplicates)


async def test_failed_invoices_scenario(db, synthetic_cases):
    case, truth = synthetic_cases["failed_invoices"]
    await _seed_scenario(db, case, truth)

    failed = await db.get_failed_invoicelines(truth.invoice_id)
    assert failed, "expected failed (REJECTED) rows for this scenario"
    total_failed = sum(row["failed_count"] for row in failed)
    assert total_failed == truth.expected_discrepancies["failed_invoicelines"]


async def test_vendor_line_insert_roundtrip(db, synthetic_cases):
    case, truth = synthetic_cases["perfect_match"]
    await _seed_scenario(db, case, truth)

    async with db._pool.acquire() as conn:
        count = await conn.fetchval(
            "SELECT COUNT(*) FROM vendorinvoiceline WHERE invoicenumber = $1;",
            truth.invoice_id,
        )
    assert count == len(case["vendor"])
