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
