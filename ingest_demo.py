"""
Standalone ingestion for demo prep — no MCP server needed.
Mirrors server.ingest_filing but runs directly against the pipeline.

    python ingest_demo.py                # default demo set (AAPL x2, MSFT, TSLA)
    python ingest_demo.py NVDA 2024      # one specific filing
"""

from __future__ import annotations

import sys

from sec_rag import config, edgar_client
from sec_rag.chunker import chunk_section
from sec_rag.parser import parse_filing_sections
from sec_rag.vectordb import VectorDB

DEMO_SET = [("AAPL", 2023), ("AAPL", 2024), ("MSFT", 2024), ("TSLA", 2024)]


def ingest(db: VectorDB, ticker: str, year: int | None) -> None:
    ticker = ticker.upper()
    print(f"--- ingesting {ticker} {year or 'latest'} ---")

    filing = edgar_client.get_10k_filing(ticker, year=year)
    if filing is None:
        print(f"  !! no 10-K found for {ticker} {year}")
        return

    fiscal_year = filing.filing_date.year if filing.filing_date else (year or 0)
    company = edgar_client.get_company(ticker)
    html = edgar_client.get_filing_html(filing)
    if not html:
        print(f"  !! could not fetch HTML for {ticker} {fiscal_year}")
        return

    sections = parse_filing_sections(html)
    total = 0
    for section in sections:
        chunks = chunk_section(
            section=section,
            ticker=ticker,
            company_name=company.name or ticker,
            cik=str(filing.cik or ""),
            filing_type="10-K",
            filing_date=str(filing.filing_date or ""),
            fiscal_year=fiscal_year,
            accession_number=str(filing.accession_number or ""),
        )
        if chunks:
            db.upsert_chunks(chunks)
            total += len(chunks)
    print(f"  ok: {total} chunks across {len(sections)} sections (FY{fiscal_year})")


def main() -> None:
    config.ensure_dirs()
    db = VectorDB()
    if len(sys.argv) >= 2:
        ticker = sys.argv[1]
        year = int(sys.argv[2]) if len(sys.argv) >= 3 else None
        ingest(db, ticker, year)
    else:
        for ticker, year in DEMO_SET:
            try:
                ingest(db, ticker, year)
            except Exception as exc:  # keep going — partial demo set beats none
                print(f"  !! FAILED {ticker} {year}: {exc}")
    print(f"\nCollection now has {db.count()} chunks. Run: python smoke_test.py")


if __name__ == "__main__":
    main()
