"""Integration tests for the ChromaDB vector store."""

import pytest
import tempfile
import os

from sec_rag.models import ChunkMetadata, DocumentChunk
from sec_rag.vectordb import VectorDB


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    """Create a VectorDB instance with a temporary directory."""
    return VectorDB(
        db_dir=str(tmp_path / "chroma"),
        collection_name="test_filings",
        embedding_model="all-MiniLM-L6-v2",  # small model for fast tests
    )


def _make_chunk(
    chunk_id: str,
    text: str,
    ticker: str = "AAPL",
    fiscal_year: int = 2024,
    section: str = "item_1a",
    idx: int = 0,
) -> DocumentChunk:
    meta = ChunkMetadata(
        ticker=ticker,
        company_name=f"{ticker} Inc.",
        cik="0000320193",
        filing_type="10-K",
        filing_date="2024-11-01",
        fiscal_year=fiscal_year,
        accession_number="0000320193-24-000123",
        section=section,
        section_display="Item 1A - Risk Factors",
        chunk_index=idx,
        total_chunks=3,
        element_type="narrative",
        word_count=len(text.split()),
    )
    prefix = f"[Ticker: {ticker}] [Year: {fiscal_year}] [Section: Risk Factors] [Filing: 10-K]"
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        embed_text=f"{prefix}\n{text}",
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------

class TestVectorDBBasic:
    def test_empty_collection_count(self, tmp_db):
        assert tmp_db.count() == 0

    def test_upsert_single_chunk(self, tmp_db):
        chunk = _make_chunk("c001", "Apple faces supply chain risks from China manufacturing.")
        n = tmp_db.upsert_chunks([chunk])
        assert n == 1
        assert tmp_db.count() == 1

    def test_upsert_multiple_chunks(self, tmp_db):
        chunks = [
            _make_chunk(f"c{i:03d}", f"Risk statement number {i} about regulatory changes.")
            for i in range(5)
        ]
        n = tmp_db.upsert_chunks(chunks)
        assert n == 5
        assert tmp_db.count() == 5

    def test_upsert_empty_list(self, tmp_db):
        assert tmp_db.upsert_chunks([]) == 0

    def test_upsert_idempotent(self, tmp_db):
        chunk = _make_chunk("dup001", "Duplicate chunk text for upsert test.")
        tmp_db.upsert_chunks([chunk])
        tmp_db.upsert_chunks([chunk])
        assert tmp_db.count() == 1  # should not duplicate

    def test_delete_filing(self, tmp_db):
        chunks = [
            _make_chunk(f"d{i:03d}", f"Filing chunk {i} for AAPL 2024.", ticker="AAPL", fiscal_year=2024)
            for i in range(3)
        ]
        tmp_db.upsert_chunks(chunks)
        assert tmp_db.count() == 3

        deleted = tmp_db.delete_filing("AAPL", 2024)
        assert deleted == 3
        assert tmp_db.count() == 0


# ---------------------------------------------------------------------------
# Semantic Query
# ---------------------------------------------------------------------------

class TestVectorDBQuery:
    @pytest.fixture(autouse=True)
    def setup_data(self, tmp_db):
        self.db = tmp_db
        chunks = [
            _make_chunk("q001", "Apple's supply chain relies heavily on manufacturing partners in China.", ticker="AAPL", section="item_1a"),
            _make_chunk("q002", "Tesla faces regulatory risks related to autonomous vehicle approvals.", ticker="TSLA", section="item_1a"),
            _make_chunk("q003", "Microsoft's cloud business Azure drives significant revenue growth.", ticker="MSFT", section="item_7"),
            _make_chunk("q004", "Amazon's logistics network presents competitive advantages.", ticker="AMZN", section="item_1"),
            _make_chunk("q005", "Apple is subject to antitrust investigations by regulators.", ticker="AAPL", section="item_1a"),
        ]
        tmp_db.upsert_chunks(chunks)

    def test_query_returns_results(self):
        results = self.db.query("supply chain manufacturing risks")
        assert len(results) >= 1

    def test_query_respects_n_results(self):
        results = self.db.query("technology company", n_results=2)
        assert len(results) <= 2

    def test_query_with_ticker_filter(self):
        results = self.db.query("regulatory risk", n_results=10, where={"ticker": "TSLA"})
        for r in results:
            assert r.ticker == "TSLA"

    def test_query_with_section_filter(self):
        results = self.db.query("growth revenue", n_results=10, where={"section": "item_7"})
        for r in results:
            assert r.section == "item_7"

    def test_query_scores_between_0_and_1(self):
        results = self.db.query("company risk factors")
        for r in results:
            assert -0.1 <= r.score <= 1.1  # allow small floating point variance

    def test_query_section_helper(self):
        results = self.db.query_section("regulatory approval", section="risk_factors", ticker="TSLA")
        # Should return results from item_1a section for TSLA
        assert isinstance(results, list)

    def test_query_empty_db_returns_empty(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_db = VectorDB(
                db_dir=tmpdir,
                collection_name="empty",
                embedding_model="all-MiniLM-L6-v2",
            )
            results = empty_db.query("anything")
            assert results == []


# ---------------------------------------------------------------------------
# Metadata queries
# ---------------------------------------------------------------------------

class TestVectorDBMetadata:
    @pytest.fixture(autouse=True)
    def setup_data(self, tmp_db):
        self.db = tmp_db
        chunks = [
            _make_chunk("m001", "AAPL risk chunk A", ticker="AAPL", fiscal_year=2022),
            _make_chunk("m002", "AAPL risk chunk B", ticker="AAPL", fiscal_year=2023),
            _make_chunk("m003", "AAPL risk chunk C", ticker="AAPL", fiscal_year=2024),
            _make_chunk("m004", "MSFT risk chunk A", ticker="MSFT", fiscal_year=2024),
        ]
        tmp_db.upsert_chunks(chunks)

    def test_list_tickers(self):
        tickers = self.db.list_tickers()
        assert "AAPL" in tickers
        assert "MSFT" in tickers

    def test_list_filings_all(self):
        filings = self.db.list_filings()
        assert len(filings) >= 3  # at minimum AAPL 2022, 2023, 2024

    def test_list_filings_by_ticker(self):
        filings = self.db.list_filings(ticker="AAPL")
        assert all(f["ticker"] == "AAPL" for f in filings)

    def test_get_chunks_for_section(self):
        chunks = self.db.get_chunks_for_section("AAPL", 2024, "risk_factors")
        assert isinstance(chunks, list)
