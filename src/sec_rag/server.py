"""FastMCP Server for SEC Filing Intelligence.

Exposes:
  Tools    : search_filings, search_by_section, compare_filings_yoy,
             get_risk_sentiment, extract_financial_metrics,
             ingest_filing, list_filings
  Resources: sec://status, sec://companies, sec://filings/{ticker}
  Prompts  : filing_analysis, risk_comparison, earnings_deep_dive
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastmcp import FastMCP

from . import config
from .comparator import FilingComparator
from .models import (
    CompareFilingsInput,
    FilingComparison,
    IngestFilingInput,
    RiskSentimentInput,
    SearchBySectionInput,
    SearchFilingsInput,
    SearchResult,
    SentimentScores,
    XBRLMetrics,
)
from .sentiment import SentimentAnalyzer
from .vectordb import VectorDB

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — initialise shared resources once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(server: FastMCP):
    config.ensure_dirs()
    db = VectorDB()
    sentiment = SentimentAnalyzer(use_finbert=False)
    comparator = FilingComparator(db, sentiment)

    server.state = {"db": db, "sentiment": sentiment, "comparator": comparator}
    logger.info("SEC Filing Intelligence server started. Collection has %d chunks.", db.count())
    yield
    logger.info("SEC Filing Intelligence server shutting down.")


# ---------------------------------------------------------------------------
# FastMCP instance
# ---------------------------------------------------------------------------

mcp = FastMCP("SEC Filing Intelligence", lifespan=lifespan)


def _db() -> VectorDB:
    return mcp.state["db"]


def _sentiment() -> SentimentAnalyzer:
    return mcp.state["sentiment"]


def _comparator() -> FilingComparator:
    return mcp.state["comparator"]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool
def search_filings(
    query: str,
    n_results: int = 10,
    ticker_filter: Optional[str] = None,
    year_filter: Optional[int] = None,
    section_filter: Optional[str] = None,
) -> list[dict]:
    """Semantic search across all ingested SEC 10-K filings.

    Args:
        query: Natural-language question or keyword search.
        n_results: Number of results to return (1–50).
        ticker_filter: Limit results to a specific ticker, e.g. "AAPL".
        year_filter: Limit results to a specific fiscal year, e.g. 2024.
        section_filter: Limit to section: risk_factors, mda, business, legal,
                        financials, or a raw key — item_1, item_1a, item_3,
                        item_7, item_8, item_7_tables, item_8_tables.

    Returns:
        List of ranked search results with text, source metadata, and relevance scores.
    """
    from .config import SECTION_ALIASES

    where: dict = {}
    conditions: list[dict] = []

    if ticker_filter:
        conditions.append({"ticker": ticker_filter.upper()})
    if year_filter:
        conditions.append({"fiscal_year": year_filter})
    if section_filter:
        resolved = SECTION_ALIASES.get(section_filter.lower(), section_filter.lower())
        conditions.append({"section": resolved})

    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    results = _db().query(query, n_results=n_results, where=where or None)
    return [r.model_dump() for r in results]


@mcp.tool
def search_by_section(
    query: str,
    section: str,
    ticker: Optional[str] = None,
    n_results: int = 10,
) -> list[dict]:
    """Search within a specific 10-K section across all companies.

    Args:
        query: What you are looking for.
        section: One of: risk_factors, mda, business, legal, financials
                 (or a raw key — item_1a, item_7, item_1, item_3, item_8).
        ticker: Optional ticker to restrict search.
        n_results: Results to return.

    Returns:
        Ranked chunks from the specified section.
    """
    results = _db().query_section(query, section, ticker=ticker, n_results=n_results)
    return [r.model_dump() for r in results]


@mcp.tool
def compare_filings_yoy(
    ticker: str,
    section: str,
    year1: int,
    year2: int,
) -> dict:
    """Compare a 10-K section across two fiscal years for the same company.

    Computes:
      - Cosine similarity (1.0 = identical, lower = more change)
      - Sentiment delta (Loughran-McDonald scores)
      - Newly added and removed risk topics

    Args:
        ticker: Stock ticker symbol, e.g. "TSLA".
        section: Section to compare: risk_factors, mda, business, legal.
        year1: Earlier fiscal year.
        year2: Later fiscal year.

    Returns:
        FilingComparison with similarity, sentiment delta, and topic changes.
    """
    result: FilingComparison = _comparator().compare(ticker, section, year1, year2)
    return result.model_dump()


@mcp.tool
def get_risk_sentiment(
    ticker: str,
    fiscal_year: Optional[int] = None,
    return_breakdown: bool = False,
) -> dict:
    """Get Loughran-McDonald sentiment scores for a company's risk factors.

    Args:
        ticker: Stock ticker symbol.
        fiscal_year: Year to analyze. Defaults to most recent ingested year.
        return_breakdown: If True, return per-chunk scores in addition to aggregate.

    Returns:
        Aggregate sentiment scores with optional per-chunk breakdown.
    """
    db = _db()
    filings = db.list_filings(ticker=ticker)
    if not filings:
        return {"error": f"No filings found for {ticker}"}

    year = fiscal_year or max(f["fiscal_year"] for f in filings if f["ticker"] == ticker.upper())
    chunks = db.get_chunks_for_section(ticker, year, "risk_factors")
    if not chunks:
        chunks = db.get_chunks_for_section(ticker, year, "item_1a")
    if not chunks:
        return {"error": f"No risk factor data found for {ticker} {year}"}

    chunk_scores = _sentiment().score_chunks(chunks, ticker, year, "risk_factors")
    aggregate = _sentiment().aggregate_scores(chunk_scores)

    result = aggregate.model_dump()
    if return_breakdown:
        result["chunk_breakdown"] = [s.model_dump() for s in chunk_scores]
    return result
