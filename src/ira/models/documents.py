"""Business-rule document models (pydantic v2).

Successor to the ad-hoc dicts returned by v01's `DocumentProcessor` and the
`/documents` API. Models only — extraction/chunking logic lives in
`services/document_service.py` and `services/rag_service.py`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(StrEnum):
    """Supported business-rule document formats."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class DocumentMeta(BaseModel):
    """Metadata for an uploaded business-rule document."""

    file_id: str = Field(..., min_length=1, description="Unique identifier for the document.")
    filename: str = Field(..., min_length=1, description="Original filename as uploaded.")
    document_type: DocumentType
    size_bytes: int = Field(..., ge=0, description="File size in bytes.")
    chunk_count: int = Field(default=0, ge=0, description="Number of embedded chunks.")
    collection: str = Field(
        default="", description="Vector-store collection holding the chunks."
    )
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ChunkInfo(BaseModel):
    """A single chunk produced from a document during ingestion."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(..., min_length=1, description="Source document filename.")
    index: int = Field(..., ge=0, description="Zero-based position of the chunk.")
    text: str = Field(..., min_length=1, description="Chunk text content.")
    word_count: int = Field(..., ge=1, description="Number of words in the chunk.")


class UploadResult(BaseModel):
    """Outcome of a document upload → chunk → embed pipeline run."""

    document: DocumentMeta
    chunks_embedded: int = Field(..., ge=0, description="Chunks written to the vector store.")
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal issues encountered (e.g. pages with no extractable text).",
    )
