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


@mcp.tool
def extract_financial_metrics(ticker: str, fiscal_year: Optional[int] = None) -> dict:
    """Extract structured XBRL financial metrics for a company.

    Returns revenue, net income, EPS, total assets, operating cash flow
    and other key metrics from XBRL-tagged financial statements.

    Args:
        ticker: Stock ticker symbol.
        fiscal_year: Year to fetch metrics for. Defaults to most recent.

    Returns:
        XBRLMetrics dict with financial figures.
    """
    from . import edgar_client

    try:
        filing = edgar_client.get_10k_filing(ticker, year=fiscal_year)
        if filing is None:
            return {"error": f"No 10-K found for {ticker} {fiscal_year}"}
        metrics: XBRLMetrics = edgar_client.extract_xbrl_metrics(filing, ticker=ticker)
        return metrics.model_dump()
    except Exception as exc:
        logger.error("extract_financial_metrics failed for %s: %s", ticker, exc)
        return {"error": str(exc)}


@mcp.tool
def ingest_filing(
    ticker: str,
    year: Optional[int] = None,
    filing_type: str = "10-K",
) -> dict:
    """Download, parse, chunk, and embed a 10-K filing into the vector store.

    This is the main ingestion pipeline:
      1. Download filing HTML from SEC EDGAR
      2. Extract key sections (Items 1, 1A, 3, 7, 8 and their tables)
      3. Chunk with structure-aware rules and metadata
      4. Embed and store in ChromaDB

    Args:
        ticker: Stock ticker symbol, e.g. "AAPL".
        year: Fiscal year. If None, ingests the most recent 10-K.
        filing_type: Currently only "10-K" is supported.

    Returns:
        Summary of ingested filing: ticker, year, sections, chunk count.
    """
    from . import edgar_client
    from .chunker import chunk_section
    from .parser import parse_filing_sections

    ticker = ticker.upper()
    logger.info("Starting ingestion for %s year=%s", ticker, year)

    # 1. Get filing
    filing = edgar_client.get_10k_filing(ticker, year=year)
    if filing is None:
        return {"error": f"Could not find 10-K for {ticker} (year={year})"}

    fiscal_year = filing.filing_date.year if filing.filing_date else (year or 0)
    filing_date = str(filing.filing_date) if filing.filing_date else ""
    accession = str(filing.accession_number or "")

    # Get company metadata
    company = edgar_client.get_company(ticker)
    company_name = company.name or ticker
    cik = str(filing.cik or "")

    # 2. Fetch HTML
    html = edgar_client.get_filing_html(filing)
    if not html:
        return {"error": f"Could not retrieve HTML for {ticker} {fiscal_year}"}

    # 3. Parse sections
    sections = parse_filing_sections(html)
    if not sections:
        return {"error": f"No sections extracted from {ticker} {fiscal_year} filing"}

    # 4. Chunk + embed + store
    db = _db()
    total_chunks = 0
    sections_ingested: list[str] = []

    for section in sections:
        chunks = chunk_section(
            section=section,
            ticker=ticker,
            company_name=company_name,
            cik=cik,
            filing_type=filing_type,
            filing_date=filing_date,
            fiscal_year=fiscal_year,
            accession_number=accession,
        )
        if chunks:
            db.upsert_chunks(chunks)
            total_chunks += len(chunks)
            if section.section_key not in sections_ingested:
                sections_ingested.append(section.section_key)

    logger.info("Ingested %s %s: %d chunks across %s", ticker, fiscal_year, total_chunks, sections_ingested)
    return {
        "ticker": ticker,
        "company_name": company_name,
        "fiscal_year": fiscal_year,
        "filing_date": filing_date,
        "sections_ingested": sections_ingested,
        "total_chunks": total_chunks,
        "status": "success",
    }


@mcp.tool
def list_filings(ticker_filter: Optional[str] = None) -> list[dict]:
    """List all filings currently indexed in the vector store.

    Args:
        ticker_filter: If provided, only show filings for that ticker.

    Returns:
        List of filing summaries with ticker, company, year, section counts.
    """
    return _db().list_filings(ticker=ticker_filter)


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

@mcp.resource("sec://status")
def system_status() -> dict:
    """RAG system status: document count, model info, companies indexed."""
    db = _db()
    return {
        "total_chunks": db.count(),
        "embedding_model": config.EMBEDDING_MODEL,
        "collection_name": config.COLLECTION_NAME,
        "indexed_tickers": db.list_tickers(),
        "db_path": str(config.DB_DIR),
        "status": "healthy",
    }


@mcp.resource("sec://companies")
def indexed_companies() -> dict:
    """All companies in the index with filing counts and year ranges."""
    db = _db()
    filings = db.list_filings()
    by_ticker: dict[str, dict] = {}
    for f in filings:
        t = f["ticker"]
        if t not in by_ticker:
            by_ticker[t] = {
                "ticker": t,
                "company_name": f["company_name"],
                "years": [],
                "total_chunks": 0,
            }
        by_ticker[t]["years"].append(f["fiscal_year"])
        by_ticker[t]["total_chunks"] += f["chunk_count"]

    for v in by_ticker.values():
        v["year_range"] = f"{min(v['years'])}–{max(v['years'])}" if v["years"] else "N/A"

    return {"companies": list(by_ticker.values()), "total_tickers": len(by_ticker)}


@mcp.resource("sec://filings/{ticker}")
def company_filings(ticker: str) -> dict:
    """All filings for a specific company with chunk counts per section."""
    filings = _db().list_filings(ticker=ticker.upper())
    return {"ticker": ticker.upper(), "filings": filings}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

@mcp.prompt
def filing_analysis(context: str, ticker: str, year: int) -> str:
    """Structured prompt to analyze a company's 10-K for key insights, risks, and strategy."""
    return f"""You are a senior financial analyst. Analyze the following excerpts from {ticker}'s {year} 10-K filing.

## Retrieved Filing Context
{context}

## Analysis Framework
Please provide a structured analysis covering:

1. **Business Overview** — Core products, services, and competitive moat
2. **Key Financial Drivers** — Revenue drivers, margin trends, growth vectors
3. **Material Risks** — Top 3-5 risks by severity and likelihood
4. **Strategic Direction** — Management's stated priorities and investments
5. **Year-over-Year Changes** — Notable shifts from prior filings if apparent
6. **Investment Implications** — Bull case, bear case, key metrics to monitor

Be specific, cite the filing text where relevant, and flag any forward-looking statements.
"""


@mcp.prompt
def risk_comparison(context_a: str, context_b: str, ticker: str) -> str:
    """Compare risk factors between two years, highlighting language changes."""
    return f"""You are a financial risk analyst specializing in SEC filing analysis.

Compare the following risk factor excerpts for {ticker} across two different years.

## Year 1 Risk Factors
{context_a}

## Year 2 Risk Factors
{context_b}

## Comparison Framework
1. **New Risks** — Risks present in Year 2 but absent (or minor) in Year 1
2. **Removed Risks** — Risks present in Year 1 but absent in Year 2
3. **Escalated Risks** — Risks present in both years with materially stronger language
4. **De-escalated Risks** — Risks present in both years with softer language
5. **Language Changes** — Shifts in specificity, quantification, or tone
6. **Signal Interpretation** — What do these changes suggest about management's outlook?

Note: Under the "Lazy Prices" hypothesis, significant filing changes predict negative returns.
Flag if the magnitude of change appears material.
"""


@mcp.prompt
def earnings_deep_dive(mda_context: str, xbrl_metrics: str) -> str:
    """Combine narrative MD&A with structured XBRL data for comprehensive earnings analysis."""
    return f"""You are a buy-side equity research analyst. Synthesize the following MD&A narrative
with structured financial metrics to produce a comprehensive earnings analysis.

## MD&A Narrative (from 10-K)
{mda_context}

## Structured Financial Metrics (XBRL)
{xbrl_metrics}

## Analysis Requirements
1. **Revenue Analysis** — Segment breakdown, growth rates, mix shifts
2. **Profitability Trends** — Gross margin, operating margin, net margin trajectory
3. **Cash Flow Quality** — Operating cash flow vs net income (accrual quality)
4. **Balance Sheet Health** — Leverage, liquidity, capital allocation
5. **Management Commentary vs. Numbers** — Does the narrative align with the data?
6. **Key Metrics to Watch** — Top 3-5 KPIs that will drive the stock next quarter

Quantify everything possible. Flag discrepancies between management tone and actual metrics.
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    mcp.run()


if __name__ == "__main__":
    main()
