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
    """Return the primary HTML document of a filing as a string.

    edgartools >=3 returns the HTML directly via Filing.html();
    older versions exposed a primary_document object with .html().
    Support both, plus a text() fallback.
    """
    try:
        html = filing.html()
        if html:
            return html
    except Exception as exc:
        logger.debug("filing.html() failed, trying legacy API: %s", exc)

    try:  # legacy edgartools (<3.0) API
        doc = getattr(filing, "primary_document", None)
        if doc is not None and hasattr(doc, "html"):
            return doc.html()
    except Exception as exc:
        logger.debug("legacy primary_document.html() failed: %s", exc)

    try:
        return filing.text()
    except Exception as exc:
        logger.error("Failed to fetch filing HTML: %s", exc)
        return None


def extract_xbrl_metrics(filing: Filing, ticker: Optional[str] = None) -> XBRLMetrics:
    """Extract structured financial metrics from XBRL data.

    Falls back to empty values if XBRL is unavailable for older filings.

    Args:
        filing: The filing to extract from.
        ticker: Ticker to label the result with. edgartools' EntityFiling
            exposes no ticker attribute, so callers that already know it
            should pass it through.
    """
    ticker = (ticker or getattr(filing, "ticker", "") or "").upper()
    fiscal_year = filing.filing_date.year if filing.filing_date else 0

    try:
        xbrl = filing.xbrl()
    except Exception as exc:
        logger.debug("XBRL unavailable for %s %s: %s", ticker, fiscal_year, exc)
        xbrl = None

    def _get(concept: str) -> Optional[float]:
        """Value of a us-gaap concept for the period this filing reports on."""
        if xbrl is None:
            return None
        try:
            # exact=True is essential: the default is regex, so "Assets" would
            # also match OtherAssetsCurrent, DeferredIncomeTaxAssetsNet, etc.
            df = xbrl.query().by_concept(f"us-gaap:{concept}", exact=True).to_dataframe()
        except Exception as exc:
            logger.debug("XBRL query failed for %s: %s", concept, exc)
            return None
        if df is None or df.empty or "numeric_value" not in df.columns:
            return None

        # Drop segment/dimension breakdowns — we want the consolidated total.
        if "is_dimensioned" in df.columns:
            df = df[~df["is_dimensioned"].astype(bool)]
        df = df.dropna(subset=["numeric_value"])
        if df.empty:
            return None

        # Comparative prior years are reported alongside the current one, so
        # pin to the period this filing is for. Durations carry period_end;
        # balance-sheet instants carry period_instant.
        period_col = next((c for c in ("period_end", "period_instant") if c in df.columns), None)
        if period_col:
            current = df[df[period_col].astype(str) == str(xbrl.period_of_report)]
            df = current if not current.empty else df.sort_values(period_col).tail(1)

        try:
            return float(df["numeric_value"].iloc[0])
        except (TypeError, ValueError, IndexError):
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
        raw=_xbrl_summary(xbrl),
    )


def _xbrl_summary(xbrl) -> dict:
    """Small, JSON-safe provenance blob for the XBRL document."""
    if xbrl is None:
        return {}
    try:
        return {
            "entity_name": str(xbrl.entity_name or ""),
            "document_type": str(xbrl.document_type or ""),
            "period_of_report": str(xbrl.period_of_report or ""),
        }
    except Exception:
        return {}


def build_filing_info(
    filing: Filing,
    sections_ingested: list[str],
    total_chunks: int,
    ticker: Optional[str] = None,
) -> FilingInfo:
    """Convert an edgartools Filing into our FilingInfo model."""
    ticker = (ticker or getattr(filing, "ticker", "") or "").upper()
    company = get_company(ticker)
    return FilingInfo(
        ticker=ticker,
        company_name=company.name or "",
        cik=str(filing.cik or ""),
        filing_type=filing.form or "10-K",
        filing_date=str(filing.filing_date) if filing.filing_date else "",
        fiscal_year=filing.filing_date.year if filing.filing_date else 0,
        accession_number=str(filing.accession_number or ""),
        sections_ingested=sections_ingested,
        total_chunks=total_chunks,
    )