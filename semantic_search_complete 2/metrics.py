"""
metrics.py — Retrieval evaluation metrics

Metrics:
  Precision@K  — Of the top-K retrieved, what fraction are relevant?
  Recall@K     — Of all relevant docs, what fraction appear in top-K?
  MRR          — Mean Reciprocal Rank: 1/rank of first relevant result
  NDCG@K       — Normalized Discounted Cumulative Gain (ranking quality)
  MAP          — Mean Average Precision
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set

import numpy as np


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class QueryGT:
    """One evaluation query with ground-truth relevant IDs."""
    query:        str
    relevant_ids: Set[str]
    description:  str = ""


@dataclass
class EvalResult:
    query:          str
    retrieved:      List[str]
    relevant:       Set[str]
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k:    Dict[int, float] = field(default_factory=dict)
    ndcg_at_k:      Dict[int, float] = field(default_factory=dict)
    mrr:            float = 0.0
    avg_precision:  float = 0.0


# ─── Metric functions ─────────────────────────────────────────────────────────

def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    hits = sum(1 for d in retrieved[:k] if d in relevant)
    return hits / k if k else 0.0


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for d in retrieved[:k] if d in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: List[str], relevant: Set[str]) -> float:
    for rank, doc in enumerate(retrieved, 1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved: List[str], relevant: Set[str]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for k, doc in enumerate(retrieved, 1):
        if doc in relevant:
            hits += 1
            total += hits / k
    return total / len(relevant)


def dcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    return sum(
        1.0 / math.log2(r + 2)
        for r, doc in enumerate(retrieved[:k])
        if doc in relevant
    )


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg_at_k(retrieved, relevant, k) / ideal if ideal else 0.0


# ─── Evaluator ────────────────────────────────────────────────────────────────

class Evaluator:
    """Run evaluation suite over labelled queries."""

    def __init__(self, k_values: List[int] | None = None):
        from config import CONFIG
        self.k_values = k_values or CONFIG.evaluation.k_values

    def evaluate_single(
        self,
        query:     str,
        relevant:  Set[str],
        retrieved: List[str],
    ) -> EvalResult:
        r = EvalResult(query=query, retrieved=retrieved, relevant=relevant)
        r.mrr           = reciprocal_rank(retrieved, relevant)
        r.avg_precision = average_precision(retrieved, relevant)
        for k in self.k_values:
            r.precision_at_k[k] = precision_at_k(retrieved, relevant, k)
            r.recall_at_k[k]    = recall_at_k(retrieved, relevant, k)
            r.ndcg_at_k[k]      = ndcg_at_k(retrieved, relevant, k)
        return r

    def evaluate(
        self,
        queries:     List[QueryGT],
        retrieve_fn: Callable[[str], List[str]],
    ) -> dict:
        """
        Full evaluation run.

        Args:
          queries     : QueryGT objects with ground-truth labels
          retrieve_fn : callable(query) → ordered list of IDs

        Returns:
          {"aggregate": {metric: score}, "per_query": [EvalResult, …]}
        """
        per_query = [
            self.evaluate_single(qgt.query, qgt.relevant_ids, retrieve_fn(qgt.query))
            for qgt in queries
        ]

        agg: dict = {
            "num_queries": len(per_query),
            "MRR":         float(np.mean([r.mrr           for r in per_query])),
            "MAP":         float(np.mean([r.avg_precision for r in per_query])),
        }
        for k in self.k_values:
            agg[f"Precision@{k}"] = float(np.mean([r.precision_at_k[k] for r in per_query]))
            agg[f"Recall@{k}"]    = float(np.mean([r.recall_at_k[k]    for r in per_query]))
            agg[f"NDCG@{k}"]      = float(np.mean([r.ndcg_at_k[k]      for r in per_query]))

        return {"aggregate": agg, "per_query": per_query}

    def print_report(self, eval_output: dict) -> None:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        agg     = eval_output["aggregate"]

        table = Table(title="Retrieval Evaluation Report", show_lines=True)
        table.add_column("Metric", style="cyan",  no_wrap=True)
        table.add_column("Score",  style="green", justify="right")

        table.add_row("Queries", str(agg["num_queries"]))
        table.add_row("MRR",     f"{agg['MRR']:.4f}")
        table.add_row("MAP",     f"{agg['MAP']:.4f}")
        for k in self.k_values:
            table.add_row(f"Precision@{k}", f"{agg[f'Precision@{k}']:.4f}")
            table.add_row(f"Recall@{k}",    f"{agg[f'Recall@{k}']:.4f}")
            table.add_row(f"NDCG@{k}",      f"{agg[f'NDCG@{k}']:.4f}")

        console.print(table)
        console.print("\n[bold]Per-Query Breakdown:[/bold]")
        for r in eval_output["per_query"]:
            hits = [d for d in r.retrieved if d in r.relevant]
            console.print(
                f"  [yellow]{r.query!r}[/yellow] | "
                f"MRR={r.mrr:.3f} | "
                f"P@{self.k_values[-1]}={r.precision_at_k.get(self.k_values[-1], 0):.3f} | "
                f"NDCG@{self.k_values[-1]}={r.ndcg_at_k.get(self.k_values[-1], 0):.3f} | "
                f"hits={len(hits)}/{len(r.relevant)}"
            )