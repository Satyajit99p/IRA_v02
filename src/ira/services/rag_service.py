"""RAG service: chunking, embedding, retrieval, and citation relevance.

Successor to v01 `service/chromadb_service.py` (`RagHelper`) plus the hybrid
retrieval that v01 embedded in the data layer. Known-debt fixes:

1. **Sentence/paragraph-aware chunking** — v01 packed a flat word budget
   (chunk_size=80) that could cut mid-sentence. v02 splits paragraphs, then
   sentences, and packs whole sentences into chunks with word overlap; a
   sentence is only hard-split if it alone exceeds the budget.
2. **Normalized relevance** — retrieval returns
   :class:`~ira.models.chat.Citation` objects with a 0–100 relevance score;
   raw L2 distances never reach the API/UI.

Preserved:
- Hybrid retrieval (dense + BM25, RRF fusion) — improved to return the top-k
  hits *with* citation metadata (v01's ``hybrid_retrieve`` returned a single
  document and discarded ids/metadata/distances).
- Collection deletion by source.
- Lazy embedding-model loading (same rationale as ``agent/router.py``).

Implements the :class:`~ira.agent.tools.BusinessRuleRetriever` Protocol via
:meth:`RagService.retrieve_rules`.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import numpy as np
import structlog
from rank_bm25 import BM25Okapi

from ira.adapters.vectorstore.chroma import ChromaAdapter, VectorHit
from ira.agent.tools import RULES_COLLECTION
from ira.models.chat import Citation

_log = structlog.get_logger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def distance_to_relevance(distance: float) -> float:
    """Convert an L2 distance into a 0–100 relevance score.

    Monotonic decreasing: distance 0 → 100; grows toward 0 as distance
    increases. ``100 / (1 + d)`` is simple, bounded, and stable for the
    normalized embeddings used at ingestion.
    """
    return round(100.0 / (1.0 + max(distance, 0.0)), 1)


def split_sentences(text: str) -> list[str]:
    """Sentence segmentation with an offline-safe fallback.

    Uses NLTK's punkt tokenizer when its data is available (v01 behaviour),
    otherwise a punctuation-based regex — no runtime download required.
    """
    try:
        from nltk.tokenize import sent_tokenize

        return sent_tokenize(text)
    except LookupError:
        return [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]


class RagService:
    """Chunk → embed → store → retrieve business-rule documents."""

    def __init__(
        self,
        vectorstore: ChromaAdapter,
        *,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 80,
        chunk_overlap: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self._vectorstore = vectorstore
        self._embedding_model_name = embedding_model
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._rrf_k = rrf_k
        self._embedder: Any = None  # lazy — loaded on first embed/retrieve

    # ------------------------------------------------------------------
    # Lazy embedding model
    # ------------------------------------------------------------------

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            _log.info("rag_embedder_loading", model=self._embedding_model_name)
            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._get_embedder().encode(
            texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True
        )
        return [embedding.tolist() for embedding in embeddings]

    # ------------------------------------------------------------------
    # Chunking (debt fix #1: sentence/paragraph-aware)
    # ------------------------------------------------------------------

    def chunk_text(
        self, text: str, chunk_size: int | None = None, chunk_overlap: int | None = None
    ) -> list[str]:
        """Split text into chunks that respect sentence boundaries.

        Paragraphs (blank-line separated) are processed independently so a
        chunk never spans a paragraph break. Whole sentences are packed until
        the word budget is reached; each new chunk starts with the last
        ``chunk_overlap`` words of the previous one for context continuity.
        A single sentence longer than the budget is hard-split as a last resort.
        """
        size = chunk_size or self._chunk_size
        overlap = chunk_overlap or self._chunk_overlap

        chunks: list[str] = []
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            current: list[str] = []  # words in the chunk being built
            for sentence in split_sentences(paragraph):
                words = sentence.split()
                if not words:
                    continue

                # Hard-split a pathological single sentence exceeding the budget.
                if len(words) > size:
                    if current:
                        chunks.append(" ".join(current))
                        current = []
                    for start in range(0, len(words), size - overlap or size):
                        chunks.append(" ".join(words[start : start + size]))
                    continue

                if current and len(current) + len(words) > size:
                    chunks.append(" ".join(current))
                    current = current[-overlap:] if overlap > 0 else []
                current.extend(words)

            if current:
                chunks.append(" ".join(current))
        return chunks

    # ------------------------------------------------------------------
    # Ingestion (v01: save_text_embeddings / save_vector_embeddings)
    # ------------------------------------------------------------------

    def save_text_embeddings(
        self,
        text_content: str,
        source_name: str,
        collection_name: str = RULES_COLLECTION,
        *,
        base_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Chunk, embed, and store text. Returns the number of chunks written."""
        if not text_content.strip():
            return 0
        chunks = self.chunk_text(text_content)
        if not chunks:
            return 0

        embeddings = self._embed(chunks)
        base = base_metadata or {}
        metadatas = [
            {
                "source_file": source_name,
                "chunk_index": index,
                "word_count": len(chunk.split()),
                **base,
            }
            for index, chunk in enumerate(chunks)
        ]
        unique = uuid.uuid4().hex[:8]
        ids = [f"{source_name}-{unique}-{index}" for index in range(len(chunks))]

        written = self._vectorstore.add_embeddings(
            collection_name, embeddings, chunks, metadatas, ids
        )
        _log.info(
            "document_embedded",
            source=source_name,
            collection=collection_name,
            chunks=written,
        )
        return written

    def save_file_embeddings(
        self, file_path: str, collection_name: str = RULES_COLLECTION
    ) -> int:
        """Read a UTF-8 text file and embed its contents (v01: save_vector_embeddings)."""
        from pathlib import Path

        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        return self.save_text_embeddings(
            text, source_name=path.name, collection_name=collection_name,
            base_metadata={"source_path": str(path)},
        )

    # ------------------------------------------------------------------
    # Retrieval (dense + hybrid, always with citations)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        collection_name: str = RULES_COLLECTION,
        *,
        n_results: int = 5,
        hybrid: bool = False,
    ) -> list[Citation]:
        """Retrieve chunks as citations with 0–100 relevance (debt fix #2)."""
        if hybrid:
            return self._hybrid_retrieve(query, collection_name, n_results)
        hits = self._dense_hits(query, collection_name, n_results)
        return [self._hit_to_citation(hit) for hit in hits]

    def _dense_hits(
        self, query: str, collection_name: str, n_results: int
    ) -> list[VectorHit]:
        (query_embedding,) = self._embed([query])
        return self._vectorstore.query(
            collection_name, query_embedding=query_embedding, n_results=n_results
        )

    def _hybrid_retrieve(
        self, query: str, collection_name: str, n_results: int
    ) -> list[Citation]:
        """Dense candidate fetch + BM25 scoring, fused with reciprocal-rank fusion.

        v01 fused BM25/TF-IDF ranks and returned exactly one document with all
        metadata stripped; v02 fuses dense and BM25 ranks and returns the
        top-k hits with their citations intact.
        """
        # Over-fetch dense candidates to give BM25 something to re-rank.
        candidates = self._dense_hits(query, collection_name, max(n_results * 3, 10))
        if not candidates:
            return []

        # Dense ranking = candidate order (ascending distance).
        dense_ranks = list(range(len(candidates)))

        # BM25 ranking over the candidate documents.
        bm25 = BM25Okapi([hit.document.lower().split() for hit in candidates])
        bm25_scores = bm25.get_scores(query.lower().split())
        bm25_ranks = list(np.argsort(-np.asarray(bm25_scores)))

        # Reciprocal-rank fusion.
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranks):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self._rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_ranks):
            idx = int(idx)
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self._rrf_k + rank + 1)

        best = sorted(rrf.items(), key=lambda item: -item[1])[:n_results]
        max_score = best[0][1] if best else 1.0

        citations: list[Citation] = []
        for idx, score in best:
            hit = candidates[idx]
            citations.append(
                Citation(
                    source=hit.source or "unknown",
                    chunk_index=hit.chunk_index,
                    text=hit.document,
                    # RRF scores aren't distances; normalise against the top score.
                    relevance=round(100.0 * score / max_score, 1),
                )
            )
        return citations

    @staticmethod
    def _hit_to_citation(hit: VectorHit) -> Citation:
        return Citation(
            source=hit.source or "unknown",
            chunk_index=hit.chunk_index,
            text=hit.document,
            relevance=distance_to_relevance(hit.distance),
        )

    # ------------------------------------------------------------------
    # BusinessRuleRetriever Protocol (consumed by agent/tools.py)
    # ------------------------------------------------------------------

    def retrieve_rules(
        self, queries: list[str], *, n_results: int = 5, hybrid: bool = False
    ) -> list[str]:
        """Rule texts for the ``suggest_business_rules`` tool."""
        citations = self.retrieve(
            " ".join(queries), RULES_COLLECTION, n_results=n_results, hybrid=hybrid
        )
        return [citation.text for citation in citations]

    # ------------------------------------------------------------------
    # Management (v01: delete_collection_by_source)
    # ------------------------------------------------------------------

    def delete_by_source(
        self, source_file: str, collection_name: str = RULES_COLLECTION
    ) -> None:
        """Remove every chunk originating from one source document."""
        self._vectorstore.delete_by_source(collection_name, source_file)

    def list_sources(self, collection_name: str = RULES_COLLECTION) -> list[dict[str, Any]]:
        """Distinct source documents with chunk counts (documents list API)."""
        return self._vectorstore.list_sources(collection_name)
