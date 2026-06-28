"""
agent.py — Semantic Search / Q&A Agent

Orchestrates the full pipeline:
  1. Ingest documents (IngestionPipeline)
  2. Embed & index chunks (Embedder + VectorStore)
  3. Build BM25 for hybrid retrieval (HybridRetriever)
  4. On query: retrieve → re-rank → (optionally) generate answer with Ollama

Usage:
    agent = QAAgent()
    agent.index_directory(Path("my_docs/"))
    results = agent.search("What is cosine similarity?")
    answer  = agent.answer("What is cosine similarity?")   # needs Ollama
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import CONFIG
from ingestion import Chunk, IngestionPipeline, RawDocument
from embedder import Embedder
from vector_store import SearchResult, VectorStore
from hybrid_retriever import HybridRetriever
from reranker import Reranker
import ollama_client as ollama


console = Console()


class QAAgent:
    """
    End-to-end Semantic Search / Q&A Agent.

    Attributes:
      embedder   : Sentence Transformer model
      store      : ChromaDB vector store
      retriever  : Hybrid BM25 + semantic retriever
      reranker   : Cross-encoder re-ranker
      pipeline   : Document ingestion + chunking
    """

    def __init__(
        self,
        use_reranker: bool  = True,
        use_hybrid:   bool  = True,
        top_k:        int   = None,
        final_top_k:  int   = None,
    ):
        self.use_reranker = use_reranker and CONFIG.retrieval.use_reranker
        self.use_hybrid   = use_hybrid
        self.top_k        = top_k       or CONFIG.retrieval.top_k
        self.final_top_k  = final_top_k or CONFIG.retrieval.final_top_k

        # Lazy-loaded to avoid importing heavy models until needed
        self._embedder:  Optional[Embedder]         = None
        self._store:     Optional[VectorStore]       = None
        self._retriever: Optional[HybridRetriever]  = None
        self._reranker:  Optional[Reranker]          = None
        self._pipeline:  Optional[IngestionPipeline] = None

        # In-memory corpus for BM25 (texts + ids)
        self._corpus_texts: List[str] = []
        self._corpus_ids:   List[str] = []

    # ── Lazy accessors ────────────────────────────────────────────────────────

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore(embedder=self.embedder)
        return self._store

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.store, top_k=self.top_k)
        return self._retriever

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    @property
    def pipeline(self) -> IngestionPipeline:
        if self._pipeline is None:
            cfg = CONFIG.chunking
            self._pipeline = IngestionPipeline(
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                min_chunk_len=cfg.min_chunk_len,
            )
        return self._pipeline

    # ── Indexing ──────────────────────────────────────────────────────────────

    def _index_chunks(self, chunks: List[Chunk]) -> None:
        """Common indexing logic: store + BM25."""
        self.store.add_chunks(chunks)
        self._corpus_texts.extend(c.text      for c in chunks)
        self._corpus_ids.extend(  c.chunk_id  for c in chunks)
        self.retriever.build_bm25(self._corpus_texts, self._corpus_ids)

    def index_directory(self, path: Path) -> "QAAgent":
        """Ingest all supported files from a directory."""
        chunks = self.pipeline.run(path)
        self._index_chunks(chunks)
        return self

    def index_file(self, path: Path) -> "QAAgent":
        """Ingest a single file."""
        chunks = self.pipeline.run(path)
        self._index_chunks(chunks)
        return self

    def index_texts(
        self, texts: List[str], titles: Optional[List[str]] = None
    ) -> "QAAgent":
        """Ingest raw strings directly."""
        docs   = self.pipeline.load_raw_texts(texts, titles)
        chunks = self.pipeline.process(docs)
        if len(chunks) == 0:
         print("No text extracted from document.")
        return self

        self._index_chunks(chunks)
        return self

    def clear_index(self) -> None:
        self.store.clear()
        self._corpus_texts.clear()
        self._corpus_ids.clear()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def search(
        self,
        query:       str,
        top_k:       int  | None = None,
        use_rerank:  bool | None = None,
        use_hybrid:  bool | None = None,
    ) -> List[SearchResult]:
        """
        Full retrieval pipeline:
          hybrid retrieval → cross-encoder re-ranking → top-K results

        Args:
          query      : natural language search query
          top_k      : number of final results
          use_rerank : override reranker flag
          use_hybrid : override hybrid flag

        Returns:
          List[SearchResult] sorted by relevance score.
        """
        final_k    = top_k      if top_k      is not None else self.final_top_k
        do_rerank  = use_rerank if use_rerank  is not None else self.use_reranker
        do_hybrid  = use_hybrid if use_hybrid  is not None else self.use_hybrid

        if self.store.count() == 0:
            console.print("[red]Index is empty. Call index_*() first.[/red]")
            return []

        # Stage 1: Retrieve candidates (larger pool for re-ranker)
        candidates = self.retriever.retrieve(
            query,
            top_k=self.top_k,
            use_hybrid=do_hybrid,
        )

        # Stage 2: Re-rank with cross-encoder
        if do_rerank and candidates:
            results = self.reranker.rerank(query, candidates, top_k=final_k)
        else:
            results = candidates[:final_k]

        return results

    # ── Answer generation (RAG with Ollama) ──────────────────────────────────

    def answer(
        self,
        query:  str,
        top_k:  int  = 5,
        stream: bool = False,
    ) -> str:
        """
        Retrieval-Augmented Generation: search + Ollama LLM.

        Requires Ollama to be running locally.
        Enable: CONFIG.ollama.enabled = True (or call directly).
        """
        if not ollama.is_ollama_running():
            return (
                "[Ollama not running] "
                "Start Ollama with `ollama serve` and pull a model with "
                "`ollama pull llama3`, then set CONFIG.ollama.enabled = True."
            )

        results = self.search(query, top_k=top_k)
        if not results:
            return "No relevant documents found for your query."

        if stream:
            full = ""
            for token in ollama.generate_answer(query, results, stream=True):
                print(token, end="", flush=True)
                full += token
            print()
            return full
        else:
            return ollama.generate_answer(query, results, stream=False)

    # ── Display helpers ───────────────────────────────────────────────────────

    def print_results(self, query: str, results: List[SearchResult]) -> None:
        console.print(f"\n[bold cyan]Query:[/bold cyan] {query}")
        console.print(f"[dim]Showing {len(results)} result(s)[/dim]\n")

        for i, r in enumerate(results, 1):
            console.print(Panel(
                f"[dim]Score:[/dim] [green]{r.score:.4f}[/green]  "
                f"[dim]Source:[/dim] [blue]{r.source or r.title}[/blue]\n\n"
                f"{r.text[:500]}{'…' if len(r.text) > 500 else ''}",
                title=f"[bold]#{i} — {r.title}[/bold]",
                border_style="cyan",
            ))

    def stats(self) -> dict:
        return {
            "indexed_chunks": self.store.count(),
            "corpus_size":    len(self._corpus_texts),
            "bm25_ready":     self.retriever._bm25 is not None,
            "reranker_ready": self._reranker is not None,
            "ollama_running": ollama.is_ollama_running(),
        }