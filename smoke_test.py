"""
SEC-RAG-MCP pre-demo smoke test
===============================
Run this 30 minutes before the demo AND right before walking in.
Verifies every component the demo depends on, fully offline
(except the optional XBRL check).

    python smoke_test.py            # core checks (offline)
    python smoke_test.py --network  # also checks SEC EDGAR reachability

Exit code 0 = everything green, safe to demo.
"""

from __future__ import annotations

import sys
import time

PASS, FAIL, WARN = "  [PASS]", "  [FAIL]", "  [warn]"
failures = 0


def check(label: str, fn):
    global failures
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        ms = (time.perf_counter() - t0) * 1000
        print(f"{PASS} {label}  ({ms:.0f} ms) {detail}")
    except Exception as exc:
        failures += 1
        print(f"{FAIL} {label}: {type(exc).__name__}: {exc}")


def main() -> int:
    print("=" * 60)
    print("SEC Filing Intelligence — demo smoke test")
    print("=" * 60)

    # 1. Imports
    def _imports():
        import chromadb  # noqa: F401
        import fastmcp   # noqa: F401
        import sentence_transformers  # noqa: F401
        from sec_rag import config, vectordb  # noqa: F401
    check("Imports (fastmcp, chromadb, sentence-transformers, sec_rag)", _imports)
    if failures:
        print("\nInstall problem — activate the venv? Run setup script again.")
        return 1

    from sec_rag import config
    from sec_rag.vectordb import VectorDB

    # 2. Vector DB present and populated
    db = VectorDB()

    def _db_count():
        n = db.count()
        if n == 0:
            raise RuntimeError("ChromaDB is EMPTY — run ingestion before the demo!")
        return f"— {n} chunks at {config.DB_DIR}"
    check("ChromaDB collection populated", _db_count)

    # 3. Expected filings indexed
    def _filings():
        filings = db.list_filings()
        if not filings:
            raise RuntimeError("no filings listed")
        tickers = sorted({f["ticker"] for f in filings})
        years = {f["ticker"]: sorted({g["fiscal_year"] for g in filings if g["ticker"] == f["ticker"]})
                 for f in filings}
        multi_year = [t for t, ys in years.items() if len(ys) >= 2]
        if not multi_year:
            print(f"{WARN} no ticker has 2+ years — the YoY comparison demo will fail!")
        return f"— {tickers}; multi-year (YoY-ready): {multi_year}"
    check("Filings indexed", _filings)

    # 4. Embedding model loads + live query round-trip
    def _query():
        results = db.query("supply chain risks", n_results=3)
        if not results:
            raise RuntimeError("query returned no results")
        top = results[0]
        return f"— top hit: {top.ticker} FY{top.fiscal_year} {top.section}"
    check("Semantic search round-trip (loads embedding model)", _query)

    # 5. Sentiment engine
    def _sentiment():
        from sec_rag.sentiment import SentimentAnalyzer
        sa = SentimentAnalyzer(use_finbert=False)
        filings = db.list_filings()
        t = filings[0]["ticker"]
        y = filings[0]["fiscal_year"]
        chunks = (db.get_chunks_for_section(t, y, "risk_factors")
                  or db.get_chunks_for_section(t, y, "item_1a"))
        if not chunks:
            raise RuntimeError(f"no risk-factor chunks for {t} {y}")
        scores = sa.aggregate_scores(sa.score_chunks(chunks[:5], t, y, "risk_factors"))
        return f"— {t} {y} negative score computed OK"
    check("Loughran-McDonald sentiment", _sentiment)

    # 6. Optional: SEC EDGAR reachable (only matters for live-ingest / XBRL tools)
    if "--network" in sys.argv:
        def _net():
            import httpx
            r = httpx.get("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany",
                          headers={"User-Agent": config.SEC_USER_AGENT}, timeout=10)
            r.raise_for_status()
        check("SEC EDGAR reachable (live-ingest fallback works)", _net)
    else:
        print(f"{WARN} network check skipped (pass --network to include). "
              "If offline, do NOT demo ingest_filing/extract_financial_metrics live.")

    print("=" * 60)
    if failures == 0:
        print("ALL GREEN — safe to demo.")
    else:
        print(f"{failures} FAILURE(S) — fix before demoing. Fallbacks in DEMO_RUNBOOK.md.")
    print("=" * 60)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
