"""
vector_store.py — ChromaDB-backed persistent vector store

ChromaDB provides:
  - HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour index
  - Persistent storage — survives restarts
  - Metadata filtering
  - Cosine / L2 / inner-product distance metrics

Learn more: https://docs.trychroma.com/docs/overview/introduction
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from config import CONFIG
from ingestion import Chunk
from embedder import Embedder


# ─── Search result ────────────────────────────────────────────────────────────

class SearchResult:
    __slots__ = ("chunk_id", "doc_id", "title", "text", "source", "score", "metadata")

    def __init__(self, chunk_id, doc_id, title, text, source, score, metadata):
        self.chunk_id = chunk_id
        self.doc_id   = doc_id
        self.title    = title
        self.text     = text
        self.source   = source
        self.score    = score
        self.metadata = metadata

    def __repr__(self):
        return f"SearchResult(title={self.title!r}, score={self.score:.4f}, text={self.text[:80]!r}…)"


# ─── VectorStore ──────────────────────────────────────────────────────────────

class VectorStore:
    """
    Wraps a ChromaDB collection.

    Indexing flow:
      chunks → embed (Sentence Transformer) → upsert into ChromaDB HNSW index

    Retrieval flow:
      query → embed → HNSW ANN search → top-K results with distances
    """

    def __init__(
        self,
        embedder:        Optional[Embedder] = None,
        collection_name: Optional[str]      = None,
        persist_dir:     Optional[str]      = None,
    ):
        self.embedder        = embedder or Embedder()
        self.collection_name = collection_name or CONFIG.vector_store.collection_name
        self.persist_dir     = persist_dir     or CONFIG.vector_store.persist_dir

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": CONFIG.vector_store.distance_metric},
        )
        print(f"[VectorStore] '{self.collection_name}' — {self._collection.count()} vectors.")

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[Chunk], show_progress: bool = True) -> None:
        if not chunks:
            return
        texts     = [c.text for c in chunks]
        ids       = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id":    c.doc_id,
                "title":     c.title,
                "source":    c.source,
                "chunk_idx": c.chunk_idx,
                **{k: str(v) for k, v in c.metadata.items()},
            }
            for c in chunks
        ]
        print(f"[VectorStore] Embedding {len(chunks)} chunks …")
        embeddings = self.embedder.embed_documents(texts, show_progress=show_progress)

        for start in range(0, len(chunks), 500):
            end = start + 500
            self._collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],
            )
        print(f"[VectorStore] ✓ Indexed {len(chunks)} chunks. Total: {self._collection.count()}")

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int            = 10,
        where: Optional[dict] = None,
    ) -> List[SearchResult]:
        """
        Semantic search: query → embed → HNSW lookup → SearchResult list.

        ChromaDB returns cosine *distance* ∈ [0, 2].
        We convert: similarity = 1 - distance  → ∈ [-1, 1]
        """
        query_vec = self.embedder.embed_query(query)
        n = min(top_k, max(self._collection.count(), 1))

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vec.tolist()],
            "n_results":        n,
            "include":          ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results = []
        for doc, meta, dist, cid in zip(
            raw["documents"][0], raw["metadatas"][0],
            raw["distances"][0], raw["ids"][0]
        ):
            results.append(SearchResult(
                chunk_id=cid,
                doc_id=meta.get("doc_id", ""),
                title=meta.get("title", ""),
                text=doc,
                source=meta.get("source", ""),
                score=1.0 - dist,
                metadata={k: v for k, v in meta.items()
                           if k not in ("doc_id", "title", "source", "chunk_idx")},
            ))
        return sorted(results, key=lambda r: r.score, reverse=True)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": CONFIG.vector_store.distance_metric},
        )
        print(f"[VectorStore] Collection '{self.collection_name}' cleared.")

    def get_all(self) -> dict:
        return self._collection.get(include=["documents", "metadatas"])