"""Retrieval Evaluation Harness.

Computes Recall@K, MRR, Precision@K, and latency benchmarks against the
golden query set in golden_queries.json.

Usage:
    python eval/run_eval.py [--k 5 10] [--output eval/results/eval_results.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
GOLDEN_QUERIES_PATH = EVAL_DIR / "golden_queries.json"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(results: list[dict], expected_keywords: list[str], k: int) -> float:
    """Recall@K: fraction of expected keywords found in the top-K results.

    Returns 1.0 if any expected keyword appears in the top-K combined text,
    0.0 otherwise. For multi-keyword queries, uses an "any keyword" heuristic.
    """
    top_k = results[:k]
    combined = " ".join(r.get("text", "").lower() for r in top_k)
    matched = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return matched / len(expected_keywords) if expected_keywords else 0.0


def precision_at_k(results: list[dict], expected_keywords: list[str], k: int) -> float:
    """Precision@K: fraction of top-K results that contain at least one expected keyword."""
    top_k = results[:k]
    if not top_k:
        return 0.0
    relevant = sum(
        1 for r in top_k
        if any(kw.lower() in r.get("text", "").lower() for kw in expected_keywords)
    )
    return relevant / len(top_k)


def mean_reciprocal_rank(results: list[dict], expected_keywords: list[str]) -> float:
    """MRR: reciprocal rank of the first relevant result."""
    for rank, r in enumerate(results, start=1):
        text = r.get("text", "").lower()
        if any(kw.lower() in text for kw in expected_keywords):
            return 1.0 / rank
    return 0.0


def section_accuracy(results: list[dict], expected_sections: list[str]) -> float:
    """Fraction of top results whose section matches expected sections."""
    if not results or not expected_sections:
        return 0.0
    correct = sum(1 for r in results if r.get("section", "") in expected_sections)
    return correct / len(results)


def ticker_accuracy(results: list[dict], expected_tickers: list[str]) -> float:
    """Fraction of top results from expected tickers."""
    if not results or not expected_tickers:
        return 1.0  # query is cross-company, so any ticker is valid
    expected_upper = [t.upper() for t in expected_tickers]
    correct = sum(1 for r in results if r.get("ticker", "").upper() in expected_upper)
    return correct / len(results)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def run_eval(ks: list[int] = [5, 10], output_path: str | None = None) -> dict[str, Any]:
    """Run the full evaluation against the golden query set.

    Args:
        ks: List of K values for Recall@K and Precision@K.
        output_path: Optional CSV path to save per-query results.

    Returns:
        Dict of aggregate metrics.
    """
    from sec_rag.vectordb import VectorDB

    db = VectorDB()

    if db.count() == 0:
        logger.error("Vector DB is empty. Run ingestion first: python -m sec_rag.server ingest")
        return {}

    with open(GOLDEN_QUERIES_PATH) as f:
        queries = json.load(f)

    logger.info("Running evaluation on %d queries, K=%s", len(queries), ks)

    rows: list[dict] = []
    latencies: list[float] = []

    for q in queries:
        query_text = q["query"]
        expected_keywords = q.get("expected_keywords", [])
        expected_sections = q.get("expected_sections", [])
        expected_tickers = q.get("expected_tickers", [])

        # Time the query
        start = time.perf_counter()
        raw_results = db.query(query_text, n_results=max(ks))
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        results_dicts = [r.model_dump() for r in raw_results]

        row: dict[str, Any] = {
            "query_id": q["id"],
            "query": query_text[:60],
            "type": q.get("type", ""),
            "difficulty": q.get("difficulty", ""),
            "latency_ms": round(elapsed_ms, 2),
        }

        for k in ks:
            row[f"recall@{k}"] = round(recall_at_k(results_dicts, expected_keywords, k), 4)
            row[f"precision@{k}"] = round(precision_at_k(results_dicts, expected_keywords, k), 4)

        row["mrr"] = round(mean_reciprocal_rank(results_dicts, expected_keywords), 4)
        row["section_acc"] = round(section_accuracy(results_dicts, expected_sections), 4)
        row["ticker_acc"] = round(ticker_accuracy(results_dicts, expected_tickers), 4)

        rows.append(row)
        logger.debug(
            "  [%s] %s | R@5=%.3f MRR=%.3f latency=%.0fms",
            q["id"], query_text[:40], row.get("recall@5", 0), row["mrr"], elapsed_ms,
        )

    # Aggregate metrics
    agg: dict[str, Any] = {}
    for k in ks:
        agg[f"avg_recall@{k}"] = round(sum(r[f"recall@{k}"] for r in rows) / len(rows), 4)
        agg[f"avg_precision@{k}"] = round(sum(r[f"precision@{k}"] for r in rows) / len(rows), 4)
    agg["avg_mrr"] = round(sum(r["mrr"] for r in rows) / len(rows), 4)
    agg["avg_section_acc"] = round(sum(r["section_acc"] for r in rows) / len(rows), 4)
    agg["avg_ticker_acc"] = round(sum(r["ticker_acc"] for r in rows) / len(rows), 4)
    agg["p50_latency_ms"] = round(sorted(latencies)[len(latencies) // 2], 2)
    agg["p95_latency_ms"] = round(sorted(latencies)[int(len(latencies) * 0.95)], 2)
    agg["avg_latency_ms"] = round(sum(latencies) / len(latencies), 2)
    agg["num_queries"] = len(rows)

    # Print summary
    logger.info("\n=== EVALUATION RESULTS ===")
    for k in ks:
        logger.info("Recall@%d:    %.4f", k, agg[f"avg_recall@{k}"])
        logger.info("Precision@%d: %.4f", k, agg[f"avg_precision@{k}"])
    logger.info("MRR:          %.4f", agg["avg_mrr"])
    logger.info("Section Acc:  %.4f", agg["avg_section_acc"])
    logger.info("Ticker Acc:   %.4f", agg["avg_ticker_acc"])
    logger.info("Latency p50:  %.0f ms", agg["p50_latency_ms"])
    logger.info("Latency p95:  %.0f ms", agg["p95_latency_ms"])

    # Save to CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = output_path or str(RESULTS_DIR / "eval_results.csv")
    fieldnames = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Per-query results saved to %s", out)
    return agg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run retrieval evaluation")
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10], help="K values for Recall@K")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()
    run_eval(ks=args.k, output_path=args.output)


if __name__ == "__main__":
    main()
