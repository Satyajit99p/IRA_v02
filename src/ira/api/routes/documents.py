"""Business-rule document routes: upload, list, delete."""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from ira.api.deps import get_document_service, get_settings_dep
from ira.api.uploads import read_validated_upload
from ira.core.exceptions import DocumentProcessingError
from ira.core.settings import Settings
from ira.models.documents import UploadResult
from ira.services.document_service import DocumentService

_log = structlog.get_logger(__name__)

router = APIRouter()


@router.post("/documents/upload", response_model=UploadResult)
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_settings_dep),
) -> UploadResult:
    """Upload a business-rule document (PDF/DOCX/TXT); chunks are embedded immediately."""
    content = await read_validated_upload(
        file,
        max_bytes=settings.max_file_size_bytes,
        allowed_extensions=settings.allowed_document_extensions,
    )

    try:
        return service.process_document(content, file.filename)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.message
        ) from exc


@router.get("/documents")
async def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> list[dict]:
    """Uploaded source documents with their chunk counts."""
    return service.list_documents()


@router.delete("/documents/{source_file}")
async def delete_document(
    source_file: str,
    service: DocumentService = Depends(get_document_service),
) -> dict:
    """Remove a document's chunks from the vector store."""
    service.delete_document(source_file)
    _log.info("document_deleted", source_file=source_file)
    return {"deleted": source_file}
