"""File upload routes.

Uploads are stored under ``settings.upload_dir/{session_id}/`` and recorded
against the session. There is **no static mount** — files are only reachable
through these validated API routes (v01 exposed the whole ``uploads/``
directory publicly).
"""

from __future__ import annotations

import mimetypes
import uuid
from pathlib import Path

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.api.deps import get_chat_db, get_settings_dep
from ira.core.settings import Settings

_log = structlog.get_logger(__name__)

router = APIRouter()


def _validated_upload_path(settings: Settings, session_id: str, filename: str) -> Path:
    """Resolve an upload path strictly inside the upload directory."""
    root = Path(settings.upload_dir).resolve()
    path = (root / session_id / filename).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file path"
        )
    return path


@router.post("/files/upload/{session_id}")
async def upload_file(
    session_id: str,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> dict:
    """Upload a vendor invoice file to a chat session."""
    if not chat_db.get_session(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No filename provided"
        )

    extension = Path(file.filename).suffix.lower()
    if extension not in settings.allowed_invoice_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File type not allowed. Allowed types: "
            + ", ".join(settings.allowed_invoice_extensions),
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
    if len(contents) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Maximum size: {settings.max_file_size_bytes} bytes",
        )

    unique_filename = f"{uuid.uuid4()}_{Path(file.filename).name}"
    path = _validated_upload_path(settings, session_id, unique_filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)

    mime_type, _ = mimetypes.guess_type(file.filename)
    record = chat_db.add_session_file(
        session_id=session_id,
        filename=file.filename,
        file_path=str(path),
        file_size=len(contents),
        mime_type=mime_type or file.content_type or "application/octet-stream",
    )
    chat_db.update_file_status(record.get("id", ""), "processed")
    _log.info(
        "file_uploaded", session_id=session_id, filename=file.filename, bytes=len(contents)
    )
    return {**record, "processing_status": "processed"}


@router.get("/files/{session_id}")
async def list_session_files(
    session_id: str,
    chat_db: SupabaseAdapter = Depends(get_chat_db),
) -> list[dict]:
    """List files uploaded to a session."""
    if not chat_db.get_session(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired"
        )
    return chat_db.get_session_files(session_id)
