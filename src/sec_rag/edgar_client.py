"""SEC EDGAR API wrapper using edgartools.

Handles ticker → CIK mapping, 10-K filing download, XBRL extraction.
Rate limiting (10 req/sec) is handled by edgartools internally.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import edgar
from edgar import Company, Filing

from . import config
from .models import FilingInfo, XBRLMetrics

logger = logging.getLogger(__name__)


def _configure_edgar() -> None:
    """Set the SEC user-agent required by SEC ToS."""
    edgar.set_identity(config.SEC_USER_AGENT)


_configure_edgar()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_company(ticker: str) -> Company:
    """Return an edgartools Company object for the given ticker."""
    return Company(ticker.upper())


def list_10k_filings(ticker: str, start_year: Optional[int] = None, end_year: Optional[int] = None) -> list[Filing]:
    """Return a list of 10-K Filing objects for the given ticker, newest first.

    Args:
        ticker: Stock ticker symbol.
        start_year: Earliest fiscal year to include (inclusive).
        end_year: Latest fiscal year to include (inclusive).

    Returns:
        List of Filing objects sorted descending by filing date.
    """
    company = get_company(ticker)
    filings = company.get_filings(form="10-K")

    results: list[Filing] = []
    for f in filings:
        filing_year = f.filing_date.year if f.filing_date else None
        if start_year and filing_year and filing_year < start_year:
            continue
        if end_year and filing_year and filing_year > end_year:
            continue
        results.append(f)

    return results


def get_10k_filing(ticker: str, year: Optional[int] = None) -> Optional[Filing]:
    """Get a specific 10-K filing.

    Args:
        ticker: Stock ticker symbol.
        year: Fiscal year. If None, returns the most recent 10-K.

    Returns:
        Filing object or None if not found.
    """
    filings = list_10k_filings(ticker)
    if not filings:
        logger.warning("No 10-K filings found for %s", ticker)
        return None

    if year is None:
        return filings[0]

    for f in filings:
        filing_year = f.filing_date.year if f.filing_date else None
        if filing_year == year:
            return f

    logger.warning("No 10-K filing found for %s in year %s", ticker, year)
    return None


def get_filing_html(filing: Filing) -> Optional[str]:
    """Return the primary HTML document of a filing as a string."""
    try:
        doc = filing.primary_document
        if doc is None:
            return None
        return doc.html()
    except Exception as exc:
        logger.error("Failed to fetch filing HTML: %s", exc)
        return None


def extract_xbrl_metrics(filing: Filing) -> XBRLMetrics:
    """Extract structured financial metrics from XBRL data.

    Falls back to empty values if XBRL is unavailable for older filings.
    """
    ticker = filing.ticker or ""
    fiscal_year = filing.filing_date.year if filing.filing_date else 0
    raw: dict = {}

    try:
        xbrl = filing.xbrl()
        if xbrl is not None:
            df = xbrl.facts
            if df is not None and not df.empty:
                raw = df.to_dict(orient="records")[:50]  # cap for serialization
    except Exception as exc:
        logger.debug("XBRL extraction failed for %s %s: %s", ticker, fiscal_year, exc)

    # Try to pull common concepts
    def _get(concept: str) -> Optional[float]:
        try:
            xbrl = filing.xbrl()
            if xbrl is None:
                return None
            val = xbrl.get_concept(concept)
            if val is not None:
                return float(val)
        except Exception:
            pass
        return None

    return XBRLMetrics(
        ticker=ticker,
        fiscal_year=fiscal_year,
        revenue=_get("Revenues") or _get("RevenueFromContractWithCustomerExcludingAssessedTax"),
        net_income=_get("NetIncomeLoss"),
        eps_basic=_get("EarningsPerShareBasic"),
        eps_diluted=_get("EarningsPerShareDiluted"),
        total_assets=_get("Assets"),
        total_liabilities=_get("Liabilities"),
        operating_cash_flow=_get("NetCashProvidedByUsedInOperatingActivities"),
        raw={"sample": raw[:5]} if raw else {},
    )


def build_filing_info(filing: Filing, sections_ingested: list[str], total_chunks: int) -> FilingInfo:
    """Convert an edgartools Filing into our FilingInfo model."""
    company = get_company(filing.ticker or "")
    return FilingInfo(
        ticker=(filing.ticker or "").upper(),
        company_name=company.name or "",
        cik=str(filing.cik or ""),
        filing_type=filing.form or "10-K",
        filing_date=str(filing.filing_date) if filing.filing_date else "",
        fiscal_year=filing.filing_date.year if filing.filing_date else 0,
        accession_number=str(filing.accession_number or ""),
        sections_ingested=sections_ingested,
        total_chunks=total_chunks,
    )
