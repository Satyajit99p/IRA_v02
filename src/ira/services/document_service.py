"""Business-rule document processing service.

Successor to v01 `backend/app/services/document_service.py`
(`DocumentProcessor`). Extraction behaviour is preserved:

- **PDF** — pdfplumber, page-by-page text-layer extraction.
- **DOCX** — python-docx, non-empty paragraph iteration.
- **TXT** — UTF-8 with Latin-1 fallback.

Chunking + embedding are delegated to the injected
:class:`~ira.services.rag_service.RagService` (v01 constructed its own
``RagHelper``), and results are typed (:class:`~ira.models.documents.UploadResult`)
instead of ad-hoc dicts.

v02 also processes uploads **in memory** (``io.BytesIO``) — the v01
temp-file/cleanup dance is gone.

Known limitation (out of scope for this pass, flagged for a future phase):
    pdfplumber only reads the PDF *text layer*. Scanned or image-based PDFs
    yield no text and are rejected with "no text content extracted". An OCR
    fallback (e.g. pytesseract + pdf2image, or a cloud document-intelligence
    service) would be required to support them.
"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime

import pdfplumber
import structlog
from docx import Document

from ira.core.exceptions import DocumentProcessingError
from ira.models.documents import DocumentMeta, DocumentType, UploadResult
from ira.services.rag_service import RagService

_log = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = {f".{doc_type.value}" for doc_type in DocumentType}


class DocumentService:
    """Extract text from uploaded documents and hand off to the RAG pipeline."""

    def __init__(self, rag: RagService, *, collection_name: str | None = None) -> None:
        self._rag = rag
        self._collection_name = collection_name  # None → RagService default (rules collection)

    # ------------------------------------------------------------------
    # Extraction (v01 behaviour preserved)
    # ------------------------------------------------------------------

    def extract_text_from_pdf(self, content: bytes, filename: str) -> tuple[str, list[str]]:
        """Text-layer extraction via pdfplumber. No OCR — see module docstring.

        Returns (text, warnings); pages without extractable text are reported
        as warnings rather than silently skipped (v01 skipped them silently).
        """
        warnings: list[str] = []
        try:
            pages: list[str] = []
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for number, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text()
                    if page_text:
                        pages.append(page_text)
                    else:
                        warnings.append(f"page {number} has no extractable text")
            return "\n\n".join(pages), warnings
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed to extract text from PDF",
                detail={"filename": filename, "error": str(exc)},
            ) from exc

    def extract_text_from_docx(self, content: bytes, filename: str) -> str:
        """Paragraph-level extraction via python-docx."""
        try:
            document = Document(io.BytesIO(content))
            paragraphs = [
                paragraph.text.strip()
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]
            return "\n\n".join(paragraphs)
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed to extract text from DOCX",
                detail={"filename": filename, "error": str(exc)},
            ) from exc

    def extract_text_from_txt(self, content: bytes, filename: str) -> str:
        """Decode plain text: UTF-8 first, Latin-1 fallback (v01 behaviour)."""
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                return content.decode("latin-1")
            except Exception as exc:
                raise DocumentProcessingError(
                    "Failed to decode TXT file",
                    detail={"filename": filename, "error": str(exc)},
                ) from exc

    def _extract(self, content: bytes, filename: str, doc_type: DocumentType) -> tuple[str, list[str]]:
        if doc_type is DocumentType.PDF:
            return self.extract_text_from_pdf(content, filename)
        if doc_type is DocumentType.DOCX:
            return self.extract_text_from_docx(content, filename), []
        return self.extract_text_from_txt(content, filename), []

    @staticmethod
    def _document_type_for(filename: str) -> DocumentType:
        extension = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
        if extension not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file type: {extension or '(none)'}",
                detail={"filename": filename, "supported": sorted(SUPPORTED_EXTENSIONS)},
            )
        return DocumentType(extension.lstrip("."))

    # ------------------------------------------------------------------
    # Processing pipeline
    # ------------------------------------------------------------------

    def process_document(self, content: bytes, filename: str) -> UploadResult:
        """Extract → chunk → embed one uploaded document.

        Raises DocumentProcessingError on unsupported types, extraction
        failures, or files with no extractable text.
        """
        doc_type = self._document_type_for(filename)
        text, warnings = self._extract(content, filename, doc_type)

        if not text.strip():
            raise DocumentProcessingError(
                "No text content extracted from file",
                detail={"filename": filename, "warnings": warnings},
            )

        uploaded_at = datetime.now(UTC)
        kwargs = {"collection_name": self._collection_name} if self._collection_name else {}
        chunks = self._rag.save_text_embeddings(
            text,
            source_name=filename,
            base_metadata={
                "file_type": doc_type.value,
                "file_size": len(content),
                "upload_date": uploaded_at.isoformat(),
            },
            **kwargs,
        )

        meta = DocumentMeta(
            file_id=uuid.uuid4().hex,
            filename=filename,
            document_type=doc_type,
            size_bytes=len(content),
            chunk_count=chunks,
            collection=self._collection_name or "",
            uploaded_at=uploaded_at,
        )
        _log.info(
            "document_processed",
            filename=filename,
            type=doc_type.value,
            chunks=chunks,
            warnings=len(warnings),
        )
        return UploadResult(document=meta, chunks_embedded=chunks, warnings=warnings)

    def process_documents(
        self, items: list[tuple[bytes, str]]
    ) -> dict[str, object]:
        """Process multiple (content, filename) uploads; aggregate like v01.

        Individual failures are collected, not raised, so one bad file does
        not abort the batch.
        """
        processed: list[UploadResult] = []
        failed: list[dict[str, str]] = []
        for content, filename in items:
            try:
                processed.append(self.process_document(content, filename))
            except DocumentProcessingError as exc:
                _log.warning("document_processing_failed", filename=filename, error=exc.message)
                failed.append({"filename": filename, "error": exc.message, "status": "failed"})

        return {
            "processed_documents": processed,
            "failed_documents": failed,
            "total_files": len(items),
            "success_count": len(processed),
            "failure_count": len(failed),
            "total_chunks": sum(result.chunks_embedded for result in processed),
        }

    # ------------------------------------------------------------------
    # Listing / deletion (backs the documents API)
    # ------------------------------------------------------------------

    def list_documents(self) -> list[dict[str, object]]:
        """Distinct uploaded source documents with chunk counts."""
        if self._collection_name:
            return self._rag.list_sources(self._collection_name)
        return self._rag.list_sources()

    def delete_document(self, source_file: str) -> None:
        """Remove a document's chunks from the vector store."""
        if self._collection_name:
            self._rag.delete_by_source(source_file, self._collection_name)
        else:
            self._rag.delete_by_source(source_file)
