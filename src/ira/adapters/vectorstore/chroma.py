"""ChromaDB vector-store adapter.

Successor to v01 `data/chromadb_da.py`. Differences:

- Supports **both** a local persistent store (``chromadb.PersistentClient``)
  and **Chroma Cloud** (``chromadb.CloudClient``), selected via
  ``settings.vectorstore`` (``local`` | ``cloud``) per the approved local-dev
  topology. v01 was hard-wired to Chroma Cloud.
- Credentials/paths are injected (no ``os.getenv`` at import time).
- Query results are returned as typed :class:`VectorHit` records that always
  carry the citation metadata (source filename, chunk index, distance) —
  v01's ``hybrid_retrieve`` discarded metadata/ids/distances entirely.
- Pure data access: the BM25/TF-IDF/RRF hybrid re-ranking that v01 embedded
  here is business logic and moves to ``services/rag_service.py``, operating
  on the hits this adapter returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Self

import chromadb
import structlog

from ira.core.exceptions import VectorStoreError
from ira.core.settings import Settings

_log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class VectorHit:
    """One retrieved chunk with full citation metadata."""

    id: str
    document: str
    source: str
    chunk_index: int
    distance: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ChromaAdapter:
    """Thin, typed wrapper over a ChromaDB client (local or cloud)."""

    def __init__(self, client: chromadb.api.ClientAPI) -> None:
        self._client = client

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def local(cls, persist_dir: str) -> Self:
        """On-disk persistent store for dev/offline use."""
        try:
            client = chromadb.PersistentClient(path=persist_dir)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to create local ChromaDB client",
                detail={"persist_dir": persist_dir, "error": str(exc)},
            ) from exc
        _log.info("chroma_client_created", mode="local", persist_dir=persist_dir)
        return cls(client)

    @classmethod
    def cloud(cls, api_key: str, tenant: str, database: str) -> Self:
        """Chroma Cloud client (v01's only mode)."""
        try:
            client = chromadb.CloudClient(api_key=api_key, tenant=tenant, database=database)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to create Chroma Cloud client", detail={"error": str(exc)}
            ) from exc
        _log.info("chroma_client_created", mode="cloud", database=database)
        return cls(client)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build the adapter according to ``settings.vectorstore``."""
        if settings.vectorstore == "cloud":
            return cls.cloud(
                api_key=settings.chroma_api_key,
                tenant=settings.chroma_tenant,
                database=settings.chroma_database,
            )
        return cls.local(settings.chroma_persist_dir)

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def add_embeddings(
        self,
        collection_name: str,
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str],
    ) -> int:
        """Upsert pre-computed embeddings with their documents and metadata.

        Metadata entries are expected to include ``source_file`` and
        ``chunk_index`` (set by the RAG service) so hits can be cited.
        Returns the number of records written.
        """
        if not embeddings:
            return 0
        if not (len(embeddings) == len(documents) == len(metadatas) == len(ids)):
            raise VectorStoreError(
                "embeddings/documents/metadatas/ids length mismatch",
                detail={
                    "embeddings": len(embeddings),
                    "documents": len(documents),
                    "metadatas": len(metadatas),
                    "ids": len(ids),
                },
            )
        try:
            collection = self._client.get_or_create_collection(collection_name)
            collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                ids=ids,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Failed to add embeddings",
                detail={"collection": collection_name, "error": str(exc)},
            ) from exc
        return len(embeddings)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def query(
        self,
        collection_name: str,
        *,
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        n_results: int = 5,
    ) -> list[VectorHit]:
        """Dense retrieval returning typed hits with citation metadata.

        Provide either a pre-computed ``query_embedding`` (preferred — must be
        produced by the same model used at ingestion) or a raw ``query_text``
        (Chroma's default embedding function is used).
        """
        if (query_embedding is None) == (query_text is None):
            raise VectorStoreError("Provide exactly one of query_embedding or query_text")
        try:
            collection = self._client.get_collection(collection_name)
            results = collection.query(
                **(
                    {"query_embeddings": [query_embedding]}
                    if query_embedding is not None
                    else {"query_texts": [query_text]}
                ),
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                "Vector query failed",
                detail={"collection": collection_name, "error": str(exc)},
            ) from exc

        hits: list[VectorHit] = []
        ids = results.get("ids") or [[]]
        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]
        for hit_id, document, metadata, distance in zip(
            ids[0], documents[0], metadatas[0] or [], distances[0], strict=False
        ):
            meta = dict(metadata or {})
            hits.append(
                VectorHit(
                    id=hit_id,
                    document=document,
                    source=str(meta.get("source_file", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=float(distance),
                    metadata=meta,
                )
            )
        return hits

    def list_sources(self, collection_name: str) -> list[dict[str, Any]]:
        """Distinct source documents in a collection with their chunk counts."""
        try:
            collection = self._client.get_or_create_collection(collection_name)
            records = collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(
                "Failed to list sources",
                detail={"collection": collection_name, "error": str(exc)},
            ) from exc

        counts: dict[str, int] = {}
        for meta in records.get("metadatas") or []:
            source = str((meta or {}).get("source_file", ""))
            if source:
                counts[source] = counts.get(source, 0) + 1
        return [
            {"source_file": source, "chunk_count": count}
            for source, count in sorted(counts.items())
        ]

    # ------------------------------------------------------------------
    # Deletes
    # ------------------------------------------------------------------

    def delete_by_source(self, collection_name: str, source_file: str) -> None:
        """Remove all chunks originating from one source document
        (v01: ``delete_collection_by_source``, used by the documents DELETE API)."""
        try:
            collection = self._client.get_collection(collection_name)
            collection.delete(where={"source_file": source_file})
        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete by source",
                detail={
                    "collection": collection_name,
                    "source_file": source_file,
                    "error": str(exc),
                },
            ) from exc
        _log.info(
            "chunks_deleted_by_source", collection=collection_name, source_file=source_file
        )

    def delete_collection(self, collection_name: str) -> None:
        """Drop an entire collection."""
        try:
            self._client.delete_collection(collection_name)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete collection",
                detail={"collection": collection_name, "error": str(exc)},
            ) from exc
        _log.info("collection_deleted", collection=collection_name)
