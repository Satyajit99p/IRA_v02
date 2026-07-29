"""Chat routes: sessions and messages.

Thin handlers over :class:`~ira.services.chat_service.ChatService` and the
chat persistence adapter — no orchestration logic here.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.api.deps import get_chat_db, get_chat_service
from ira.core.exceptions import SessionNotFoundError
from ira.models.chat import ChatResponse
from ira.services.chat_service import ChatService

_log = structlog.get_logger(__name__)

router = APIRouter()


# --- Request models (API boundary only) ---

class CreateSessionRequest(BaseModel):
    model_preference: str = "llama3.2"
    expires_hours: int = Field(default=24, ge=1, le=168)
    current_invoice_id: str | None = None
    metadata: dict[str, Any] | None = None


class UpdateSessionRequest(BaseModel):
    model_preference: str | None = None
    current_invoice_id: str | None = None
    metadata: dict[str, Any] | None = None


class SendMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=10_000)
    metadata: dict[str, Any] | None = None
    use_hybrid_search: bool = False


# --- Sessions ---

@router.post("/chat/sessions")
async def create_session(
    request: CreateSessionRequest,
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> dict:
    session = chat_db.create_session(
        model_preference=request.model_preference,
        expires_hours=request.expires_hours,
        current_invoice_id=request.current_invoice_id,
        metadata=request.metadata or {},
    )
    if not session:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create session",
        )
    return session


@router.get("/chat/sessions/{session_id}")
async def get_session(
    session_id: str,
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> dict:
    session = chat_db.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    return session


@router.put("/chat/sessions/{session_id}")
async def update_session(
    session_id: str,
    request: UpdateSessionRequest,
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> dict:
    update_data = request.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No fields to update"
        )
    updated = chat_db.update_session(session_id, **update_data)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    return updated


@router.get("/chat/sessions/{session_id}/messages")
async def get_messages(
    session_id: str,
    limit: int = 100,
    offset: int = 0,
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> list[dict]:
    if not chat_db.get_session(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    return chat_db.get_messages(session_id, limit=limit, offset=offset)


# --- Messages ---

@router.post("/chat/sessions/{session_id}/messages", response_model=ChatResponse)
async def send_message(
    session_id: str,
    request: SendMessageRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Process one chat turn; process steps and citations are inline in the response."""
    try:
        return await chat_service.process_message(
            session_id,
            request.content,
            metadata=request.metadata,
            use_hybrid_search=request.use_hybrid_search,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=exc.message
        ) from exc
