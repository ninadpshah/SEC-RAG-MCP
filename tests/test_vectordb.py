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
