"""Model management routes: list available LLM models, select per session."""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.adapters.llm.base import LLMProvider
from ira.api.deps import get_chat_db, get_llm_providers, get_settings_dep
from ira.core.exceptions import LLMProviderError
from ira.core.settings import Settings

_log = structlog.get_logger(__name__)

router = APIRouter()


class SelectModelRequest(BaseModel):
    model_name: str
    provider: str = "ollama"


@router.get("/models")
async def list_models(
    providers: dict[str, LLMProvider] = Depends(get_llm_providers),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    """Available models per configured provider."""
    models: dict[str, list[str]] = {}
    for name, provider in providers.items():
        try:
            models[name] = await provider.list_models()
        except LLMProviderError as exc:
            _log.warning("model_listing_failed", provider=name, error=exc.message)
            models[name] = []
    return {"models": models, "default_model": settings.default_model}


@router.get("/models/health")
async def models_health(
    providers: dict[str, LLMProvider] = Depends(get_llm_providers),
) -> dict:
    """Reachability of each configured provider."""
    health: dict[str, bool] = {}
    for name, provider in providers.items():
        try:
            await provider.list_models()
            health[name] = True
        except LLMProviderError:
            health[name] = False
    return {
        "status": "healthy" if any(health.values()) else "unhealthy",
        "providers": health,
    }


@router.post("/models/select/{session_id}")
async def select_model(
    session_id: str,
    request: SelectModelRequest,
    providers: dict[str, LLMProvider] = Depends(get_llm_providers),
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> dict:
    """Set the model preference for a session (mid-session switching)."""
    if request.provider not in providers:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown provider: {request.provider}",
        )
    updated = chat_db.update_session(session_id, model_preference=request.model_name)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    return {"session_id": session_id, "model_preference": request.model_name}
