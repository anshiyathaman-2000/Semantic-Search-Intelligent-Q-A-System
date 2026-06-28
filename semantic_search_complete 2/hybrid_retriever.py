"""
hybrid_retriever.py — Hybrid BM25 + Semantic Retrieval

Why hybrid?
  - Semantic search (dense): understands meaning, handles synonyms, paraphrases
  - BM25 (sparse):           excels at exact keyword matching, rare terms, IDs
  - Hybrid:                  best of both worlds

Fusion: Reciprocal Rank Fusion (RRF)
  score(d) = Σ  1 / (k + rank(d, list_i))
  Simple, robust, no score normalisation needed across lists.

Learn more: https://www.pinecone.io/learn/series/rag/rerankers/
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from config import CONFIG
from vector_store import SearchResult, VectorStore


# ─── BM25 index ───────────────────────────────────────────────────────────────

class BM25Index:
    """In-memory BM25Okapi index over a text corpus."""

    def __init__(self, corpus: List[str]):
        tokenized  = [doc.lower().split() for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)
        self._corpus = corpus

    def top_k(self, query: str, k: int = 10) -> List[int]:
        scores = self._bm25.get_scores(query.lower().split())
        return list(np.argsort(scores)[::-1][:k])


# ─── RRF ──────────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    rankings: List[List[str]],
    k: int = 60,
) -> Dict[str, float]:
    """
    Merge multiple ranked ID lists via RRF.
    Higher score = more relevant.
    """
    scores: Dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return scores


# ─── Hybrid Retriever ─────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Two-stage hybrid retriever:
      Stage 1 — BM25 + vector search (candidate generation, top 2K)
      Stage 2 — RRF fusion + α-weighted score blend → top K

    Usage:
        retriever = HybridRetriever(vector_store)
        retriever.build_bm25(texts, ids)
        results = retriever.retrieve("what is cosine similarity?")
    """

    def __init__(
        self,
        vector_store: VectorStore,
        alpha: float = None,
        top_k: int   = None,
    ):
        self.vector_store = vector_store
        self.alpha        = alpha if alpha is not None else CONFIG.retrieval.hybrid_alpha
        self.top_k        = top_k if top_k is not None else CONFIG.retrieval.top_k
        self._bm25:         Optional[BM25Index] = None
        self._chunk_id_map: Dict[int, str]      = {}
        self._id_to_result: Dict[str, SearchResult] = {}

    def build_bm25(self, chunk_texts: List[str], chunk_ids: List[str]) -> None:
        assert len(chunk_texts) == len(chunk_ids)
        if len(chunk_texts) == 0:
         print("No chunks available for BM25.")
        return

        self._bm25 = BM25Index(chunk_texts)
        self._chunk_id_map = {i: cid for i, cid in enumerate(chunk_ids)}
        print(f"[Hybrid] BM25 index built over {len(chunk_texts)} chunks.")

    def retrieve(
        self,
        query:      str,
        top_k:      int  | None = None,
        where:      dict | None = None,
        use_hybrid: bool = True,
    ) -> List[SearchResult]:
        k = top_k or self.top_k

        # Semantic leg
        semantic_results = self.vector_store.search(query, top_k=k * 2, where=where)
        self._id_to_result.update({r.chunk_id: r for r in semantic_results})

        if not use_hybrid or self._bm25 is None:
            return semantic_results[:k]

        # BM25 leg
        bm25_top = self._bm25.top_k(query, k=k * 2)
        bm25_ids = [self._chunk_id_map[i] for i in bm25_top]

        # RRF fusion
        semantic_ids = [r.chunk_id for r in semantic_results]
        rrf_scores   = reciprocal_rank_fusion([semantic_ids, bm25_ids])

        # α-blend: prioritise semantic score, use RRF for tie-breaking
        merged: Dict[str, float] = {}
        for cid, rrf in rrf_scores.items():
            sem = self._id_to_result[cid].score if cid in self._id_to_result else 0.0
            merged[cid] = self.alpha * sem + (1 - self.alpha) * rrf

        sorted_ids = sorted(merged, key=lambda x: merged[x], reverse=True)[:k]

        final = []
        for cid in sorted_ids:
            if cid in self._id_to_result:
                r = self._id_to_result[cid]
                r.score = merged[cid]
                final.append(r)
        return final