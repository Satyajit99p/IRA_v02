"""Semantic tool router — 3-stage hybrid classifier.

Port of v01 `agent/tool_selector_model.py` (`SemanticMatcher`):

Stage 1 — Lexical    : TF-IDF cosine similarity (unigrams + bigrams)
Stage 2 — Semantic   : Sentence-BERT bi-encoder (``all-MiniLM-L6-v2``)
Stage 3 — Contextual : Cross-encoder re-ranking of the top-k candidates

Final score = weighted blend, default (0.15, 0.50, 0.35).

v02 changes:
- **Lazy model loading** — SentenceTransformer / CrossEncoder weights (500+ MB
  cold-start download, flagged in the inventory) load on first ``predict()``,
  not at import or construction time. The API process starts instantly; the
  first routed query pays the one-time cost.
- **Routes against tools.py directly** — :meth:`ToolRouter.for_tools` builds
  the class descriptions from the typed tool definitions (via
  :func:`~ira.agent.tools.tool_schemas`), not a separately maintained list.
- Structured logging instead of prints; the demo classes/queries and
  ``print_result`` helper are dropped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if TYPE_CHECKING:
    from ira.agent.tools import ReconciliationTools

_log = structlog.get_logger(__name__)


class ToolRouter:
    """Match a free-text query to one of N tool descriptions.

    Heavy models are loaded on first use; construction is cheap.
    """

    def __init__(
        self,
        class_descriptions: dict[str, str],
        *,
        bi_encoder_model: str = "all-MiniLM-L6-v2",
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        weights: tuple[float, float, float] = (0.15, 0.50, 0.35),
        top_k_rerank: int = 3,
    ) -> None:
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("Weights must sum to 1.0")
        if not class_descriptions:
            raise ValueError("At least one class description is required")
        if top_k_rerank > len(class_descriptions):
            raise ValueError("top_k_rerank exceeds the number of classes")

        self.classes = list(class_descriptions.keys())
        self.descriptions = list(class_descriptions.values())
        self.weights = weights
        self.top_k_rerank = top_k_rerank
        self._bi_encoder_model = bi_encoder_model
        self._cross_encoder_model = cross_encoder_model

        # Lazily initialised on first predict() — see _ensure_loaded().
        self._bi_encoder: Any = None
        self._cross_encoder: Any = None
        self._desc_embeddings: np.ndarray | None = None
        self._tfidf: TfidfVectorizer | None = None
        self._desc_tfidf: Any = None

    @classmethod
    def for_tools(cls, tools: ReconciliationTools, **kwargs: Any) -> ToolRouter:
        """Build a router over the reconciliation tools' own descriptions.

        Descriptions come from the same typed definitions the MCP server and
        chat agent use — single source of truth, no schema drift.
        """
        from ira.agent.tools import tool_schemas

        class_descriptions = {
            schema["function"]["name"]: schema["function"]["description"]
            for schema in tool_schemas(tools)
        }
        return cls(class_descriptions, **kwargs)

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._bi_encoder is not None

    def _ensure_loaded(self) -> None:
        """Load models and pre-compute description features on first use."""
        if self.is_loaded:
            return
        # Import here as well: sentence_transformers pulls in torch, which is
        # itself a slow import that shouldn't tax process startup.
        from sentence_transformers import CrossEncoder, SentenceTransformer

        _log.info(
            "router_models_loading",
            bi_encoder=self._bi_encoder_model,
            cross_encoder=self._cross_encoder_model,
            classes=len(self.classes),
        )
        self._bi_encoder = SentenceTransformer(self._bi_encoder_model)
        self._desc_embeddings = self._bi_encoder.encode(
            self.descriptions, convert_to_numpy=True, show_progress_bar=False
        )
        self._cross_encoder = CrossEncoder(self._cross_encoder_model)
        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            analyzer="word",
            stop_words="english",
        )
        self._tfidf.fit(self.descriptions)
        self._desc_tfidf = self._tfidf.transform(self.descriptions)
        _log.info("router_models_loaded", classes=self.classes)

    # ------------------------------------------------------------------
    # Prediction (v01 semantics preserved)
    # ------------------------------------------------------------------

    def predict(self, query: str) -> dict[str, Any]:
        """Predict the best matching tool for a query.

        Returns a dict with ``predicted_class``, ``confidence`` (0–1 hybrid
        score), ``ranking`` (all classes sorted by score), and ``breakdown``
        (per-stage scores for transparency).
        """
        self._ensure_loaded()
        assert self._tfidf is not None and self._desc_embeddings is not None

        query = query.strip()

        # Stage 1: Lexical (TF-IDF cosine)
        query_tfidf = self._tfidf.transform([query])
        lexical_scores = cosine_similarity(query_tfidf, self._desc_tfidf)[0]

        # Stage 2: Semantic (bi-encoder cosine)
        query_emb = self._bi_encoder.encode([query], convert_to_numpy=True)
        semantic_scores = cosine_similarity(query_emb, self._desc_embeddings)[0]

        # Stage 3: Contextual (cross-encoder on top-k bi-encoder candidates)
        top_k_idx = np.argsort(semantic_scores)[::-1][: self.top_k_rerank]
        pairs = [(query, self.descriptions[i]) for i in top_k_idx]
        raw_cx_scores = self._cross_encoder.predict(pairs)

        # Sigmoid-normalise cross-encoder logits → [0, 1]
        contextual_scores = np.zeros(len(self.classes))
        for idx, raw in zip(top_k_idx, raw_cx_scores, strict=False):
            contextual_scores[idx] = 1.0 / (1.0 + np.exp(-float(raw)))

        # Hybrid blend
        w_lex, w_sem, w_ctx = self.weights
        final_scores = (
            w_lex * lexical_scores + w_sem * semantic_scores + w_ctx * contextual_scores
        )

        best_idx = int(np.argmax(final_scores))
        sorted_classes = sorted(
            zip(self.classes, final_scores, strict=True), key=lambda pair: -pair[1]
        )

        return {
            "predicted_class": self.classes[best_idx],
            "confidence": round(float(final_scores[best_idx]), 4),
            "ranking": [(cls, round(float(score), 4)) for cls, score in sorted_classes],
            "breakdown": {
                "lexical": {
                    cls: round(float(score), 4)
                    for cls, score in zip(self.classes, lexical_scores, strict=True)
                },
                "semantic": {
                    cls: round(float(score), 4)
                    for cls, score in zip(self.classes, semantic_scores, strict=True)
                },
                "contextual": {
                    cls: round(float(score), 4)
                    for cls, score in zip(self.classes, contextual_scores, strict=True)
                },
            },
        }

    def predict_batch(self, queries: list[str]) -> list[dict[str, Any]]:
        """Run :meth:`predict` over a list of queries."""
        return [self.predict(query) for query in queries]
