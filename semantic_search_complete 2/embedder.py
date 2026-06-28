"""
embedder.py — Text embedding engine using Sentence Transformers (HuggingFace)

Concepts covered:
  - Tokenization: text → token IDs → pooled vector
  - Dense embeddings: fixed-size float vectors capturing semantic meaning
  - L2 normalisation: makes dot product == cosine similarity
  - Cosine similarity: angle between vectors → semantic closeness
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

from config import CONFIG


class Embedder:
    """
    Wraps SentenceTransformer for encoding text into dense embeddings.

    How it works:
      1. Tokenise text into subword tokens (WordPiece / BPE)
      2. Pass tokens through transformer → contextual token embeddings
      3. Mean-pool token embeddings → single sentence vector
      4. (Optional) L2-normalise so ||v|| = 1

    With normalised vectors:
      cosine_similarity(a, b) = dot(a, b)   ← fast for retrieval
    """

    def __init__(
        self,
        model_name: str | None = None,
        device:     str | None = None,
        batch_size: int | None = None,
    ):
        self.model_name = model_name or CONFIG.embedding.model_name
        self.device     = device     or CONFIG.embedding.device
        self.batch_size = batch_size or CONFIG.embedding.batch_size
        self.normalize  = CONFIG.embedding.normalize_embeddings

        print(f"[Embedder] Loading: {self.model_name} on {self.device}")
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self.dim    = self._model.get_sentence_embedding_dimension()
        print(f"[Embedder] Embedding dim: {self.dim}")

    # ── Core encoding ─────────────────────────────────────────────────────────

    def embed(
        self,
        texts: Union[str, List[str]],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode one or more strings into L2-normalised vectors.

        Returns shape (dim,) for single string, (N, dim) for list.
        """
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vectors[0] if single else vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query."""
        return self.embed(query)

    def embed_documents(
        self, texts: List[str], show_progress: bool = True
    ) -> np.ndarray:
        """Embed a collection of documents."""
        return self.embed(texts, show_progress=show_progress)

    # ── Similarity helpers ────────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity = cos(θ) between two vectors.
          = dot(a, b) / (||a|| * ||b||)
        Range: [-1, 1].  1 = identical direction, 0 = orthogonal, -1 = opposite.
        """
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a, b))

    def batch_cosine_similarity(
        self,
        query_vec: np.ndarray,   # shape (dim,)
        doc_vecs:  np.ndarray,   # shape (N, dim)
    ) -> np.ndarray:             # shape (N,)
        """Vectorised cosine similarity between a query and N documents."""
        return sk_cosine(query_vec.reshape(1, -1), doc_vecs)[0]

    def most_similar(
        self,
        query:  str,
        corpus: List[str],
        top_k:  int = 5,
    ) -> List[dict]:
        """Nearest-neighbour search without a vector store (small corpora)."""
        qv  = self.embed_query(query)
        dvs = self.embed_documents(corpus, show_progress=False)
        scores = self.batch_cosine_similarity(qv, dvs)
        top    = np.argsort(scores)[::-1][:top_k]
        return [{"index": int(i), "text": corpus[i], "score": float(scores[i])} for i in top]