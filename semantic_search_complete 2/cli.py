"""
cli.py — Interactive Command-Line Interface for the Q&A Agent

Commands:
  python cli.py index   <path>     — Index a file or directory
  python cli.py search  <query>    — Semantic search
  python cli.py ask     <query>    — RAG Q&A with Ollama
  python cli.py eval               — Run evaluation suite
  python cli.py demo               — Quick demo with built-in sample data
  python cli.py stats              — Show index statistics
"""

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from agent import QAAgent
from metrics import Evaluator, QueryGT

app     = typer.Typer(help="Semantic Search / Q&A Agent CLI", add_completion=False)
console = Console()

# Global agent instance (shared across commands)
_agent: Optional[QAAgent] = None


def get_agent() -> QAAgent:
    global _agent
    if _agent is None:
        _agent = QAAgent()
    return _agent


# ─── Commands ─────────────────────────────────────────────────────────────────

@app.command()
def index(
    path: str = typer.Argument(..., help="Path to file or directory to index"),
    clear: bool = typer.Option(False, "--clear", help="Clear existing index first"),
):
    """Index documents from a file or directory."""
    agent = get_agent()
    p = Path(path)
    if not p.exists():
        console.print(f"[red]Path not found: {path}[/red]")
        raise typer.Exit(1)

    if clear:
        agent.clear_index()
        console.print("[yellow]Index cleared.[/yellow]")

    with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"), console=console) as prog:
        task = prog.add_task("Indexing …", total=None)
        if p.is_dir():
            agent.index_directory(p)
        else:
            agent.index_file(p)
        prog.update(task, description="Done!")

    console.print(f"\n[green]✓[/green] Index now contains [bold]{agent.store.count()}[/bold] chunks.")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
    no_rerank: bool = typer.Option(False, "--no-rerank", help="Skip re-ranking"),
    semantic_only: bool = typer.Option(False, "--semantic-only", help="Pure semantic (no BM25)"),
):
    """Semantic search over indexed documents."""
    agent = get_agent()
    results = agent.search(
        query,
        top_k=top_k,
        use_rerank=not no_rerank,
        use_hybrid=not semantic_only,
    )
    if results:
        agent.print_results(query, results)
    else:
        console.print("[yellow]No results. Index documents first with: python cli.py index <path>[/yellow]")


@app.command()
def ask(
    query: str = typer.Argument(..., help="Your question"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Context passages to use"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream tokens"),
):
    """Ask a question — retrieves context and generates answer with Ollama."""
    agent = get_agent()
    console.print(f"\n[bold cyan]Question:[/bold cyan] {query}\n")
    console.print("[bold]Retrieving context …[/bold]")

    results = agent.search(query, top_k=top_k)
    if not results:
        console.print("[yellow]No relevant documents found.[/yellow]")
        raise typer.Exit()

    console.print(f"[dim]Using {len(results)} passages as context[/dim]\n")
    console.print("[bold]Answer:[/bold]")
    answer = agent.answer(query, top_k=top_k, stream=stream)
    if not stream:
        console.print(answer)

    console.print("\n[dim]─── Sources ───[/dim]")
    for i, r in enumerate(results, 1):
        console.print(f"  [{i}] {r.title} (score={r.score:.3f})")


@app.command()
def eval():
    """Run built-in evaluation suite (requires sample_data to be indexed)."""
    agent = get_agent()

    if agent.store.count() == 0:
        console.print("[yellow]Index is empty. Run: python cli.py demo  first.[/yellow]")
        raise typer.Exit()

    # --- Ground-truth queries for the built-in sample data ---
    # After running `demo`, the index contains NLP/AI topic docs.
    # These queries test whether the system retrieves the right passages.
    test_queries = [
        QueryGT(
            query="what is cosine similarity",
            relevant_ids=set(),   # filled below after retrieval IDs known
            description="Cosine similarity concept query",
        ),
        QueryGT(
            query="how do transformer models work",
            relevant_ids=set(),
            description="Transformer architecture",
        ),
        QueryGT(
            query="what is BM25",
            relevant_ids=set(),
            description="BM25 sparse retrieval",
        ),
    ]

    # For demo purposes: treat the top result from a "gold" search as ground truth
    console.print("[cyan]Building pseudo ground-truth from top-1 semantic results …[/cyan]")
    pure_semantic = QAAgent(use_reranker=False, use_hybrid=False)
    pure_semantic._embedder  = agent.embedder
    pure_semantic._store     = agent.store
    pure_semantic._retriever = agent.retriever

    for qgt in test_queries:
        gold = agent.search(qgt.query, top_k=1, use_rerank=False)
        if gold:
            qgt.relevant_ids = {gold[0].chunk_id}

    evaluator = Evaluator()

    def retrieve_fn(q: str) -> list:
        return [r.chunk_id for r in agent.search(q, top_k=10)]

    output = evaluator.evaluate(test_queries, retrieve_fn)
    evaluator.print_report(output)


@app.command()
def demo():
    """Load built-in sample data and run a quick end-to-end demo."""
    agent = get_agent()
    agent.clear_index()

    # ── Sample corpus: NLP / IR concepts ──────────────────────────────────────
    SAMPLE_TEXTS = [
        (
            "Introduction to Embeddings",
            "Word embeddings are dense vector representations of words that capture semantic "
            "meaning. Unlike one-hot encodings, embeddings place semantically similar words "
            "close together in vector space. Popular models include Word2Vec, GloVe, and "
            "FastText. Sentence embeddings extend this idea to full sentences using models "
            "like Sentence-BERT (SBERT)."
        ),
        (
            "Cosine Similarity",
            "Cosine similarity measures the cosine of the angle between two non-zero vectors. "
            "It equals the dot product of the vectors divided by the product of their norms. "
            "For L2-normalised vectors, cosine similarity simplifies to just the dot product. "
            "Values range from -1 (opposite) to 1 (identical). It is widely used in NLP for "
            "comparing text embeddings."
        ),
        (
            "Transformer Architecture",
            "The Transformer model, introduced in 'Attention is All You Need' (Vaswani et al. "
            "2017), uses self-attention mechanisms to process sequences in parallel. It consists "
            "of encoder and decoder stacks with multi-head attention, feed-forward layers, and "
            "residual connections. BERT is a transformer trained with masked language modelling."
        ),
        (
            "BM25 Sparse Retrieval",
            "BM25 (Best Match 25) is a probabilistic ranking function used in information "
            "retrieval. It scores documents based on term frequency (TF), inverse document "
            "frequency (IDF), and document length normalisation. BM25 is highly effective for "
            "exact keyword matching and is the backbone of Elasticsearch and many search engines."
        ),
        (
            "Retrieval-Augmented Generation",
            "RAG (Retrieval-Augmented Generation) combines a retriever with a large language "
            "model. Given a query, the retriever fetches relevant documents from a knowledge "
            "base. The LLM then generates an answer conditioned on the retrieved context. This "
            "reduces hallucination and keeps knowledge up to date without retraining."
        ),
        (
            "ChromaDB Vector Database",
            "ChromaDB is an open-source vector database designed for AI applications. It stores "
            "embeddings alongside metadata and supports fast approximate nearest-neighbour "
            "search using the HNSW algorithm. ChromaDB can run in-memory or with persistence "
            "and supports filtering by metadata. It integrates easily with LangChain and "
            "Sentence Transformers."
        ),
        (
            "Cross-Encoder Re-Ranking",
            "Cross-encoders take a (query, document) pair as input and output a relevance score. "
            "Unlike bi-encoders, which encode query and document independently, cross-encoders "
            "use full attention between the two texts, making them much more accurate but slower. "
            "They are typically used in a two-stage pipeline: fast bi-encoder retrieval followed "
            "by precise cross-encoder re-ranking."
        ),
        (
            "Reciprocal Rank Fusion",
            "Reciprocal Rank Fusion (RRF) is a score fusion technique that merges multiple "
            "ranked lists without requiring score normalisation. Each document receives a score "
            "of 1/(k + rank) from each list, and scores are summed across lists. RRF is simple, "
            "robust, and often outperforms more complex fusion methods in hybrid search."
        ),
        (
            "Tokenisation in NLP",
            "Tokenisation splits raw text into smaller units called tokens. Word tokenisation "
            "splits on whitespace and punctuation. Subword tokenisation (BPE, WordPiece) handles "
            "unknown words by splitting them into known subwords. Modern LLMs use subword "
            "tokenisers like tiktoken (GPT) or SentencePiece (T5, LLaMA). NLTK provides "
            "rule-based sentence and word tokenisers."
        ),
        (
            "Precision and Recall in IR",
            "Precision@K measures the fraction of the top-K retrieved documents that are "
            "relevant. Recall@K measures the fraction of all relevant documents that appear "
            "in the top-K results. NDCG (Normalised Discounted Cumulative Gain) accounts "
            "for ranking position: relevant documents appearing earlier score higher. "
            "MRR (Mean Reciprocal Rank) measures where the first relevant result appears."
        ),
    ]

    titles = [t for t, _ in SAMPLE_TEXTS]
    texts  = [c for _, c in SAMPLE_TEXTS]

    console.print(Panel(
        "[bold green]Semantic Search Q&A Agent — Demo[/bold green]\n"
        "Indexing 10 NLP/IR concept documents …",
        border_style="green",
    ))

    agent.index_texts(texts, titles=titles)

    # ── Demo queries ──────────────────────────────────────────────────────────
    demo_queries = [
        "how do I measure text similarity?",
        "what is the difference between BM25 and semantic search?",
        "explain retrieval augmented generation",
        "how does re-ranking improve search quality?",
    ]

    for q in demo_queries:
        results = agent.search(q, top_k=3)
        agent.print_results(q, results)
        console.print()

    console.print(
        Panel(
            f"[green]✓ Demo complete![/green]\n"
            f"  Indexed: {agent.store.count()} chunks\n\n"
            f"[bold]Next steps:[/bold]\n"
            f"  python cli.py search  'your query here'\n"
            f"  python cli.py index   path/to/your/docs/\n"
            f"  python cli.py ask     'your question'   (needs Ollama)\n"
            f"  python cli.py eval",
            border_style="green",
        )
    )


@app.command()
def stats():
    """Show index and system statistics."""
    agent = get_agent()
    s = agent.stats()
    console.print(Panel(
        "\n".join([
            f"[cyan]Indexed chunks:[/cyan]   {s['indexed_chunks']}",
            f"[cyan]BM25 ready:[/cyan]       {s['bm25_ready']}",
            f"[cyan]Reranker ready:[/cyan]   {s['reranker_ready']}",
            f"[cyan]Ollama running:[/cyan]   {s['ollama_running']}",
        ]),
        title="[bold]System Status[/bold]",
        border_style="blue",
    ))


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()