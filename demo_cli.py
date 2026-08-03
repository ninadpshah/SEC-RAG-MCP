"""
SEC Filing Intelligence — standalone demo CLI (no MCP client needed)
====================================================================
Plan A for the demo is Claude Desktop calling the MCP server.
This script is Plan B: it exercises the SAME code paths (VectorDB,
FilingComparator, SentimentAnalyzer) directly, so if the MCP client
misbehaves you can still demo everything from a terminal.

    python demo_cli.py status
    python demo_cli.py search "supply chain risks" --ticker AAPL
    python demo_cli.py search "artificial intelligence risks" --section risk_factors
    python demo_cli.py sentiment AAPL
    python demo_cli.py compare AAPL --section risk_factors --y1 2023 --y2 2024
    python demo_cli.py demo          # runs the full scripted sequence
"""

from __future__ import annotations

import argparse
import textwrap
import time

from sec_rag import config
from sec_rag.comparator import FilingComparator
from sec_rag.config import SECTION_ALIASES
from sec_rag.sentiment import SentimentAnalyzer
from sec_rag.vectordb import VectorDB

RULE = "-" * 72


def get_state():
    db = VectorDB()
    sa = SentimentAnalyzer(use_finbert=False)
    return db, sa, FilingComparator(db, sa)


def cmd_status(db, *_):
    print(RULE)
    print(f"Collection : {config.COLLECTION_NAME}  ({db.count()} chunks)")
    print(f"Embeddings : {config.EMBEDDING_MODEL}")
    print(f"DB path    : {config.DB_DIR}")
    print(RULE)
    for f in db.list_filings():
        print(f"  {f['ticker']:<6} FY{f['fiscal_year']}  {f['company_name']}"
              f"  — {f['chunk_count']} chunks")
    print(RULE)


def cmd_search(db, query: str, ticker=None, year=None, section=None, n=5):
    where_parts = []
    if ticker:
        where_parts.append({"ticker": ticker.upper()})
    if year:
        where_parts.append({"fiscal_year": int(year)})
    if section:
        resolved = SECTION_ALIASES.get(section.lower(), section.lower())
        where_parts.append({"section": resolved})
    where = (where_parts[0] if len(where_parts) == 1
             else {"$and": where_parts} if where_parts else None)

    t0 = time.perf_counter()
    results = db.query(query, n_results=n, where=where)
    ms = (time.perf_counter() - t0) * 1000

    print(RULE)
    print(f'QUERY: "{query}"   filters={where or "none"}   ({ms:.0f} ms)')
    print(RULE)
    for i, r in enumerate(results, 1):
        head = f"[{i}] {r.ticker} FY{r.fiscal_year} · {r.section_display} · score={r.score:.3f}"
        print(head)
        print(textwrap.fill(r.text[:400].replace("\n", " "), width=72,
                            initial_indent="    ", subsequent_indent="    "))
        print()
    if not results:
        print("  (no results — check filters against `status` output)")


def cmd_sentiment(db, sa, ticker: str, year=None):
    filings = [f for f in db.list_filings(ticker=ticker.upper())]
    if not filings:
        print(f"No filings for {ticker}")
        return
    y = int(year) if year else max(f["fiscal_year"] for f in filings)
    chunks = (db.get_chunks_for_section(ticker.upper(), y, "risk_factors")
              or db.get_chunks_for_section(ticker.upper(), y, "item_1a"))
    agg = sa.aggregate_scores(sa.score_chunks(chunks, ticker.upper(), y, "risk_factors"))
    print(RULE)
    print(f"Loughran-McDonald sentiment — {ticker.upper()} FY{y} Risk Factors")
    print(RULE)
    for k, v in agg.model_dump().items():
        if isinstance(v, (int, float)):
            print(f"  {k:<22} {v:.4f}" if isinstance(v, float) else f"  {k:<22} {v}")


def cmd_compare(comparator, ticker: str, section: str, y1: int, y2: int):
    print(RULE)
    print(f"Year-over-year comparison — {ticker.upper()} {section} FY{y1} vs FY{y2}")
    print("(Lazy Prices, Cohen et al. 2018: big filing changes predict returns)")
    print(RULE)
    result = comparator.compare(ticker.upper(), section, int(y1), int(y2))
    d = result.model_dump()
    print(f"  cosine_similarity      {d['cosine_similarity']:.4f}")
    print(f"  change_magnitude       {d['change_magnitude']}")
    print(f"  chunks added/removed   +{d['chunks_added']} / -{d['chunks_removed']}")
    if d.get("sentiment_delta"):
        print("  sentiment_delta:")
        for k2, v2 in d["sentiment_delta"].items():
            print(f"      {k2:<20} {v2:+.4f}")
    for key, label in (("new_risk_topics", "NEW risk topics"),
                       ("removed_risk_topics", "REMOVED risk topics")):
        if d.get(key):
            print(f"  {label}:")
            for item in d[key]:
                print(f"      - {item}")


def cmd_demo(db, sa, comparator):
    """The full scripted sequence — run this in rehearsal."""
    cmd_status(db)
    input("\n[Enter] -> semantic search, no filters ...")
    cmd_search(db, "What are the main supply chain risks?")
    input("\n[Enter] -> same search, metadata-filtered to one company/section ...")
    cmd_search(db, "What are the main supply chain risks?",
               ticker="AAPL", section="risk_factors")
    input("\n[Enter] -> sentiment scoring ...")
    cmd_sentiment(db, sa, "AAPL")
    filings = db.list_filings()
    years = {}
    for f in filings:
        years.setdefault(f["ticker"], set()).add(f["fiscal_year"])
    multi = {t: sorted(ys) for t, ys in years.items() if len(ys) >= 2}
    if multi:
        t, ys = next(iter(multi.items()))
        input(f"\n[Enter] -> the wow moment: YoY comparison for {t} ...")
        cmd_compare(comparator, t, "risk_factors", ys[-2], ys[-1])
    print("\nDone. (In the real demo, this all happens via MCP from Claude Desktop.)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--ticker")
    s.add_argument("--year")
    s.add_argument("--section")
    s.add_argument("-n", type=int, default=5)
    se = sub.add_parser("sentiment")
    se.add_argument("ticker")
    se.add_argument("--year")
    c = sub.add_parser("compare")
    c.add_argument("ticker")
    c.add_argument("--section", default="risk_factors")
    c.add_argument("--y1", type=int, required=True)
    c.add_argument("--y2", type=int, required=True)
    sub.add_parser("demo")
    a = p.parse_args()

    db, sa, comparator = get_state()
    if a.cmd == "status":
        cmd_status(db)
    elif a.cmd == "search":
        cmd_search(db, a.query, a.ticker, a.year, a.section, a.n)
    elif a.cmd == "sentiment":
        cmd_sentiment(db, sa, a.ticker, a.year)
    elif a.cmd == "compare":
        cmd_compare(comparator, a.ticker, a.section, a.y1, a.y2)
    elif a.cmd == "demo":
        cmd_demo(db, sa, comparator)


if __name__ == "__main__":
    main()
