"""Health check route."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ira.adapters.db.postgres import PostgresAdapter
from ira.api.deps import get_db, get_settings_dep
from ira.core.settings import Settings

router = APIRouter()


@router.get("/health")
async def health_check(
    settings: Settings = Depends(get_settings_dep),
    db: PostgresAdapter = Depends(get_db),
) -> dict:
    """Liveness + database reachability."""
    database_ok = await db.ping()
    return {
        "status": "healthy" if database_ok else "degraded",
        "database": "ok" if database_ok else "unreachable",
        "environment": settings.environment,
        "version": "2.0.0",
    }
