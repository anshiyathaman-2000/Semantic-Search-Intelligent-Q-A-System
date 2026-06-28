"""
reranker.py — Cross-Encoder Re-Ranker

Why re-rank?
  Bi-encoders (used in retrieval) encode query and doc independently → fast but less accurate.
  Cross-encoders read [QUERY, DOCUMENT] together as one input → slower but far more precise.

Pipeline:
  Query → bi-encoder retrieval (top 2K candidates)
        → cross-encoder re-ranking
        → return top K

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  Trained on MS MARCO passage ranking dataset.
  Output: single relevance logit (higher = more relevant).

Reference: https://www.pinecone.io/learn/series/rag/rerankers/
"""

from __future__ import annotations

from typing import List

from sentence_transformers import CrossEncoder

from config import CONFIG
from vector_store import SearchResult


class Reranker:
    """Cross-encoder re-ranker for improving top-K precision."""

    def __init__(
        self,
        model_name: str | None = None,
        device:     str | None = None,
    ):
        self.model_name = model_name or CONFIG.reranker.model_name
        self.device     = device     or CONFIG.reranker.device
        print(f"[Reranker] Loading cross-encoder: {self.model_name}")
        self._model = CrossEncoder(self.model_name, device=self.device)

    def rerank(
        self,
        query:   str,
        results: List[SearchResult],
        top_k:   int | None = None,
    ) -> List[SearchResult]:
        """
        Re-score each (query, passage) pair and return sorted results.

        Args:
          query   : original user query
          results : candidates from bi-encoder retrieval
          top_k   : how many to keep (None = all, reordered)

        Returns:
          SearchResult list sorted by cross-encoder score descending.
        """
        if not results:
            return []

        pairs  = [(query, r.text) for r in results]
        scores = self._model.predict(pairs, show_progress_bar=False)

        for r, s in zip(results, scores):
            r.score = float(s)

        reranked = sorted(results, key=lambda r: r.score, reverse=True)
        return reranked[:top_k] if top_k else reranked

    def rerank_texts(
        self,
        query: str,
        texts: List[str],
        top_k: int | None = None,
    ) -> List[dict]:
        """Rerank plain strings — returns [{"text", "score", "original_index"}]."""
        if not texts:
            return []
        pairs  = [(query, t) for t in texts]
        scores = self._model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            [{"text": t, "score": float(s), "original_index": i}
             for i, (t, s) in enumerate(zip(texts, scores))],
            key=lambda x: x["score"], reverse=True,
        )
        return ranked[:top_k] if top_k else ranked