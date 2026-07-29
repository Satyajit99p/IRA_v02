"""Seed the local database with deterministic reconciliation test data.

Design (per the approved architecture): the seed SQL and the evaluation
ground truth are produced *together* by ``evaluation/data/synthetic_generator.py``
so they can never drift apart (v01's static ``invoiceline_seed.sql`` vs
``ground_truth.json`` drift problem).

This script:
1. Invokes the synthetic generator to produce/refresh the seed artifacts.
2. Applies the generated SQL to ``DATABASE_URL``.

Until the generator lands (plan step 3.19), this exits with a clear message
rather than silently doing nothing.
"""

from __future__ import annotations

import asyncio
import sys

import asyncpg

from ira.core.settings import get_settings


async def _apply_sql(dsn: str, sql: str) -> None:
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


def main() -> int:
    settings = get_settings()

    # --- Step 1: generate seed artifacts (SQL + ground truth together) ---
    try:
        from evaluation.data.synthetic_generator import generate_seed
    except ImportError:
        print(
            "Seed generator not available yet: evaluation/data/synthetic_generator.py "
            "(plan step 3.19) has not been implemented. Nothing was seeded.",
            file=sys.stderr,
        )
        return 2

    artifacts = generate_seed()
    seed_sql_path = artifacts["seed_sql"]
    print(f"Generated seed artifacts: {artifacts}")

    # --- Step 2: apply the generated SQL ---
    sql = seed_sql_path.read_text(encoding="utf-8")
    asyncio.run(_apply_sql(settings.database_url, sql))
    print(f"Seed applied to {settings.database_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
