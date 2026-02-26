"""Experiment runner for hyperparameter sweeps.

Compares embedding models, chunk sizes, and metadata prepending strategies
to find the optimal RAG configuration for financial documents.

Results are logged to eval/results/experiments.csv.

Usage:
    python eval/run_experiments.py
    python eval/run_experiments.py --experiments embedding chunk_size
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import tempfile
import time
from itertools import product
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
GOLDEN_QUERIES_PATH = EVAL_DIR / "golden_queries.json"

# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    "embedding": {
        "description": "Compare embedding models",
        "variable": "embedding_model",
        "values": [
            "BAAI/bge-base-en-v1.5",
            "all-MiniLM-L6-v2",
            "BAAI/bge-small-en-v1.5",
        ],
    },
    "chunk_size": {
        "description": "Compare chunk sizes",
        "variable": "chunk_size",
        "values": [256, 512, 1024],
    },
    "metadata_prepend": {
        "description": "With vs without metadata prefix before embedding",
        "variable": "metadata_prepend",
        "values": [True, False],
    },
    "section_filter": {
        "description": "Pre-filter vs retrieve-all-then-filter",
        "variable": "section_filter_strategy",
        "values": ["chromadb_where", "post_filter"],
    },
}


def _quick_eval(
    db,
    queries: list[dict],
    k: int = 5,
    section_filter_strategy: str = "chromadb_where",
) -> dict[str, float]:
    """Run a quick evaluation pass and return aggregate metrics."""
    from eval.run_eval import (
        mean_reciprocal_rank,
        precision_at_k,
        recall_at_k,
        section_accuracy,
        ticker_accuracy,
    )

    recalls, precisions, mrrs, latencies = [], [], [], []

    for q in queries:
        expected_keywords = q.get("expected_keywords", [])
        expected_sections = q.get("expected_sections", [])
        expected_tickers = q.get("expected_tickers", [])

        start = time.perf_counter()

        if section_filter_strategy == "chromadb_where" and expected_sections:
            from sec_rag.config import SECTION_ALIASES
            resolved = [SECTION_ALIASES.get(s, s) for s in expected_sections]
            where = {"section": {"$in": resolved}} if len(resolved) > 1 else {"section": resolved[0]}
            raw = db.query(q["query"], n_results=k * 2, where=where)
        else:
            raw = db.query(q["query"], n_results=k * 2)
            if section_filter_strategy == "post_filter" and expected_sections:
                raw = [r for r in raw if r.section in expected_sections]

        elapsed_ms = (time.perf_counter() - start) * 1000
        results_dicts = [r.model_dump() for r in raw]

        recalls.append(recall_at_k(results_dicts, expected_keywords, k))
        precisions.append(precision_at_k(results_dicts, expected_keywords, k))
        mrrs.append(mean_reciprocal_rank(results_dicts, expected_keywords))
        latencies.append(elapsed_ms)

    n = len(queries)
    return {
        f"recall@{k}": round(sum(recalls) / n, 4),
        f"precision@{k}": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": round(sorted(latencies)[int(n * 0.95)], 2),
    }


def _build_test_db(
    embedding_model: str,
    chunk_size: int,
    use_metadata_prepend: bool,
    db_dir: str,
) -> Any:
    """Build a test VectorDB with given configuration using synthetic test data."""
    from sec_rag.chunker import chunk_section
    from sec_rag.models import ParsedSection
    from sec_rag.vectordb import VectorDB

    db = VectorDB(
        db_dir=db_dir,
        collection_name="experiment",
        embedding_model=embedding_model,
    )

    test_sections = [
        ParsedSection(
            section_key="item_1a",
            section_display="Item 1A - Risk Factors",
            raw_text=(
                "The company faces significant supply chain risks from manufacturing concentration. "
                "Regulatory changes could materially adversely affect our operations and revenue. "
                "Competition from large technology firms presents ongoing strategic challenges. "
                "Cybersecurity threats and data breach incidents could harm our reputation. "
                "Foreign exchange fluctuations may impact our international revenue significantly. "
                "Artificial intelligence regulation poses emerging risks to our products. "
                "Climate change impacts on our supply chain are increasingly material. "
                "Key person dependency on senior management creates organizational risk. "
            ) * 20,
            element_type="narrative",
        ),
        ParsedSection(
            section_key="item_7",
            section_display="Item 7 - MD&A",
            raw_text=(
                "Revenue grew 15% year over year driven by cloud services expansion. "
                "Operating margin improved to 28% reflecting cost discipline measures. "
                "Azure cloud revenue increased 29% reflecting strong enterprise demand. "
                "iPhone revenue declined slightly due to market saturation in China. "
                "Services revenue reached a record $96.2 billion up 13% year over year. "
                "Operating cash flow was strong at $118 billion enabling continued investment. "
            ) * 20,
            element_type="narrative",
        ),
    ]

    for ticker in ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]:
        for year in [2022, 2023, 2024]:
            for section in test_sections:
                chunks = chunk_section(
                    section=section,
                    ticker=ticker,
                    company_name=f"{ticker} Inc.",
                    cik="0000000000",
                    filing_type="10-K",
                    filing_date=f"{year}-11-01",
                    fiscal_year=year,
                    accession_number=f"0000000000-{year}-000000",
                    chunk_size=chunk_size,
                )

                if not use_metadata_prepend:
                    # Strip the metadata prefix from embed_text
                    for chunk in chunks:
                        chunk.embed_text = chunk.text

                db.upsert_chunks(chunks)

    return db


def run_experiments(experiment_names: list[str] | None = None) -> None:
    """Run all or specified experiments and save results to CSV."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(GOLDEN_QUERIES_PATH) as f:
        queries = json.load(f)

    # Use a subset of queries for speed during experiments
    eval_queries = queries[:20]

    to_run = experiment_names or list(EXPERIMENTS.keys())
    all_rows: list[dict] = []

    for exp_name in to_run:
        if exp_name not in EXPERIMENTS:
            logger.warning("Unknown experiment: %s. Skipping.", exp_name)
            continue

        exp = EXPERIMENTS[exp_name]
        logger.info("\n=== Experiment: %s ===", exp["description"])

        default_model = "BAAI/bge-base-en-v1.5"
        default_chunk = 512
        default_prepend = True

        for value in exp["values"]:
            model = value if exp["variable"] == "embedding_model" else default_model
            chunk_size = value if exp["variable"] == "chunk_size" else default_chunk
            prepend = value if exp["variable"] == "metadata_prepend" else default_prepend
            section_strategy = value if exp["variable"] == "section_filter_strategy" else "chromadb_where"

            logger.info("  Testing: %s = %s", exp["variable"], value)

            with tempfile.TemporaryDirectory() as tmpdir:
                db = _build_test_db(model, chunk_size, prepend, tmpdir)
                metrics = _quick_eval(db, eval_queries, k=5, section_filter_strategy=section_strategy)

            row = {
                "experiment": exp_name,
                "variable": exp["variable"],
                "value": str(value),
                "embedding_model": model,
                "chunk_size": chunk_size,
                "metadata_prepend": prepend,
                "section_filter_strategy": section_strategy,
                **metrics,
            }
            all_rows.append(row)

            logger.info(
                "    Recall@5=%.4f | Precision@5=%.4f | MRR=%.4f | Latency=%.0f ms",
                metrics["recall@5"], metrics["precision@5"], metrics["mrr"], metrics["avg_latency_ms"],
            )

    if not all_rows:
        logger.error("No experiments ran.")
        return

    out_path = RESULTS_DIR / "experiments.csv"
    fieldnames = list(all_rows[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    logger.info("\nExperiment results saved to %s", out_path)
    _print_summary(all_rows)


def _print_summary(rows: list[dict]) -> None:
    """Print a formatted summary table of experiment results."""
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)
    print(f"{'Experiment':<20} {'Variable':<25} {'Value':<35} {'R@5':>6} {'P@5':>6} {'MRR':>6} {'Lat':>8}")
    print("-" * 80)
    for r in rows:
        print(
            f"{r['experiment']:<20} {r['variable']:<25} {str(r['value']):<35} "
            f"{r['recall@5']:>6.4f} {r['precision@5']:>6.4f} {r['mrr']:>6.4f} "
            f"{r['avg_latency_ms']:>7.0f}ms"
        )
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Run RAG configuration experiments")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS.keys()),
        default=None,
        help="Experiments to run. Defaults to all.",
    )
    args = parser.parse_args()
    run_experiments(experiment_names=args.experiments)


if __name__ == "__main__":
    main()
