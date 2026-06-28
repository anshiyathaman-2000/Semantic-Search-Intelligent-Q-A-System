"""
notebook_demo.py — Step-by-step walkthrough of every system component

Run:  python notebook_demo.py

Covers:
  Step 1  — Text cleaning & chunking
  Step 2  — Embeddings & cosine similarity
  Step 3  — ChromaDB vector store indexing
  Step 4  — Semantic search (top-K)
  Step 5  — Hybrid BM25 + semantic retrieval
  Step 6  — Cross-encoder re-ranking
  Step 7  — Evaluation (Precision@K, Recall@K, MRR, NDCG)
  Step 8  — RAG with Ollama (optional)
"""

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# Sample corpus
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_TEXTS = [
    ("Embeddings",          "Word embeddings are dense vector representations capturing semantic meaning. Sentence-BERT produces sentence-level embeddings."),
    ("Cosine Similarity",   "Cosine similarity measures the angle between two vectors. It equals dot(a,b)/(||a||·||b||). Range: [-1, 1]. Used widely in NLP."),
    ("Transformer",         "The Transformer uses self-attention to process sequences in parallel. BERT is a transformer trained with masked language modelling."),
    ("BM25",                "BM25 ranks documents by term frequency, inverse document frequency, and length normalisation. It excels at exact keyword matching."),
    ("RAG",                 "Retrieval-Augmented Generation fetches relevant documents then feeds them as context to an LLM to generate grounded answers."),
    ("ChromaDB",            "ChromaDB is an open-source vector database with HNSW ANN search, metadata filtering, and persistence. Great for embedding storage."),
    ("Cross-Encoder",       "Cross-encoders read (query, document) pairs together using full attention, producing highly accurate relevance scores for re-ranking."),
    ("RRF",                 "Reciprocal Rank Fusion merges ranked lists with score = 1/(k+rank). Simple, no normalisation needed, robust across tasks."),
    ("Tokenisation",        "Tokenisation splits text into tokens. Subword methods (BPE, WordPiece) handle unknown words. NLTK provides rule-based tokenisers."),
    ("Precision & Recall",  "Precision@K = relevant in top-K / K. Recall@K = relevant in top-K / total relevant. NDCG rewards relevant results appearing earlier."),
]

titles = [t for t, _ in SAMPLE_TEXTS]
texts  = [c for _, c in SAMPLE_TEXTS]


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 1 — Text Cleaning & Chunking[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from ingestion import clean_text, chunk_text, IngestionPipeline

raw = "  This is  a  messy\n\n\n document!  It has   extra spaces.  And weird\twhitespace. "
cleaned = clean_text(raw)
console.print(f"Raw:     {raw!r}")
console.print(f"Cleaned: {cleaned!r}\n")

long_text = " ".join(["word"] * 400)          # 400-word blob
chunks = chunk_text(long_text, chunk_size=100, chunk_overlap=20)
console.print(f"400-word text → {len(chunks)} chunks of ~100 words each\n")


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 2 — Embeddings & Cosine Similarity[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from embedder import Embedder
import numpy as np

embedder = Embedder()

pairs = [
    ("dog", "puppy"),        # similar
    ("dog", "automobile"),   # dissimilar
    ("cosine similarity", "angle between vectors"),  # semantically related
]

for a, b in pairs:
    va = embedder.embed_query(a)
    vb = embedder.embed_query(b)
    sim = embedder.cosine_similarity(va, vb)
    console.print(f"  cos({a!r:30}, {b!r:30}) = {sim:.4f}")

console.print(f"\n  Embedding dim: {embedder.dim}\n")


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 3 — Index into ChromaDB[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from ingestion import IngestionPipeline
from vector_store import VectorStore

pipeline = IngestionPipeline(chunk_size=80, chunk_overlap=10)
docs     = pipeline.load_raw_texts(texts, titles=titles)
chunks   = pipeline.process(docs)

store = VectorStore(embedder=embedder)
store.clear()
store.add_chunks(chunks)

console.print(f"\n  Indexed {store.count()} chunks into ChromaDB\n")


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 4 — Semantic Search (top-K)[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

query   = "how do I compare text similarity?"
results = store.search(query, top_k=3)

console.print(f"Query: {query!r}\n")
for i, r in enumerate(results, 1):
    console.print(f"  [{i}] score={r.score:.4f}  title={r.title!r}")
    console.print(f"       {r.text[:100]}…\n")


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 5 — Hybrid BM25 + Semantic Retrieval[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from hybrid_retriever import HybridRetriever

retriever = HybridRetriever(store, alpha=0.7, top_k=5)
retriever.build_bm25(
    [c.text for c in chunks],
    [c.chunk_id for c in chunks],
)

q2      = "BM25 keyword ranking"
hybrid  = retriever.retrieve(q2, use_hybrid=True)
console.print(f"Query: {q2!r}\n")
for i, r in enumerate(hybrid, 1):
    console.print(f"  [{i}] fused_score={r.score:.4f}  {r.title!r}")
console.print()


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 6 — Cross-Encoder Re-Ranking[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from reranker import Reranker

reranker    = Reranker()
q3          = "explain retrieval augmented generation"
candidates  = retriever.retrieve(q3, top_k=6)
reranked    = reranker.rerank(q3, candidates, top_k=3)

console.print(f"Query: {q3!r}\n")
console.print("  Before re-rank → After re-rank:")
for i, r in enumerate(reranked, 1):
    console.print(f"  [{i}] cross-encoder score={r.score:.4f}  {r.title!r}")
console.print()


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 7 — Evaluation (Precision@K, MRR, NDCG)[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

from metrics import Evaluator, QueryGT

# Build pseudo ground-truth: for each test query, the top-1 pure semantic
# result is treated as the relevant document.
test_queries_raw = [
    "how do I measure text similarity?",
    "what is BM25",
    "how does re-ranking work",
]

test_queries = []
for tq in test_queries_raw:
    gold = store.search(tq, top_k=1)
    if gold:
        test_queries.append(QueryGT(query=tq, relevant_ids={gold[0].chunk_id}))

evaluator = Evaluator(k_values=[1, 3, 5])

def retrieve_fn(q: str):
    return [r.chunk_id for r in reranker.rerank(
        q, retriever.retrieve(q, top_k=8), top_k=5
    )]

output = evaluator.evaluate(test_queries, retrieve_fn)
evaluator.print_report(output)


# ═════════════════════════════════════════════════════════════════════════════
console.print(Rule("[bold green]STEP 8 — RAG with Ollama (optional)[/bold green]"))
# ═════════════════════════════════════════════════════════════════════════════

import ollama_client as ollama

if ollama.is_ollama_running():
    q4      = "What is cosine similarity and why is it used in NLP?"
    results = store.search(q4, top_k=3)
    answer  = ollama.generate_answer(q4, results)
    console.print(Panel(answer, title=f"[bold]RAG Answer[/bold]: {q4}", border_style="green"))
else:
    console.print(Panel(
        "Ollama is not running.\n\n"
        "To enable RAG answer generation:\n"
        "  1. Install Ollama: https://ollama.com/download\n"
        "  2. ollama pull llama3\n"
        "  3. ollama serve\n"
        "  4. Re-run this script.",
        title="[yellow]Ollama not detected[/yellow]",
        border_style="yellow",
    ))

console.print(Panel(
    "[bold green]All steps complete![/bold green]\n\n"
    "Use the CLI for interactive search:\n"
    "  python cli.py demo\n"
    "  python cli.py search 'your query'\n"
    "  python cli.py ask    'your question'\n"
    "  python cli.py eval",
    border_style="green",
))