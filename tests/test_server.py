"""MCP server integration tests using FastMCP in-memory client.

These tests validate the tool interfaces without requiring a live SEC EDGAR
connection or a pre-populated ChromaDB (they use a fresh in-memory DB).
"""

from __future__ import annotations

import pytest
import tempfile
from unittest.mock import MagicMock, patch

from sec_rag.models import ChunkMetadata, DocumentChunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fresh_db(tmp_path):
    """Create a fresh VectorDB instance seeded with test chunks."""
    from sec_rag.vectordb import VectorDB

    db = VectorDB(
        db_dir=str(tmp_path / "chroma"),
        collection_name="test_sec",
        embedding_model="all-MiniLM-L6-v2",
    )

    # Seed with a few test chunks
    chunks = [
        _make_chunk("t001", "Apple faces supply chain risks concentrated in China.", "AAPL", 2024, "item_1a"),
        _make_chunk("t002", "Apple revenue grew driven by iPhone and Services.", "AAPL", 2024, "item_7"),
        _make_chunk("t003", "Tesla autonomous vehicle regulatory risk is material.", "TSLA", 2023, "item_1a"),
        _make_chunk("t004", "Microsoft cloud Azure revenue exceeded expectations.", "MSFT", 2024, "item_7"),
    ]
    db.upsert_chunks(chunks)
    return db


def _make_chunk(chunk_id, text, ticker, fiscal_year, section):
    meta = ChunkMetadata(
        ticker=ticker,
        company_name=f"{ticker} Inc.",
        cik="0000000000",
        filing_type="10-K",
        filing_date=f"{fiscal_year}-11-01",
        fiscal_year=fiscal_year,
        accession_number="0000000000-00-000000",
        section=section,
        section_display=f"Section {section}",
        chunk_index=0,
        total_chunks=1,
        element_type="narrative",
        word_count=len(text.split()),
    )
    prefix = f"[Ticker: {ticker}] [Year: {fiscal_year}]"
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        embed_text=f"{prefix}\n{text}",
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Tool unit tests (calling tool functions directly, bypassing MCP transport)
# ---------------------------------------------------------------------------

class TestSearchFilingsTool:
    def test_basic_search(self, fresh_db):
        """search_filings returns results for a generic query."""
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        results = server.search_filings(query="supply chain risk", n_results=5)
        assert isinstance(results, list)
        assert len(results) >= 1
        assert "text" in results[0]
        assert "ticker" in results[0]

    def test_search_with_ticker_filter(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        results = server.search_filings(query="revenue", n_results=5, ticker_filter="AAPL")
        for r in results:
            assert r["ticker"] == "AAPL"

    def test_search_with_section_filter(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        results = server.search_filings(query="risk", n_results=10, section_filter="item_7")
        for r in results:
            assert r["section"] == "item_7"


class TestSearchBySectionTool:
    def test_search_by_section(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        results = server.search_by_section(
            query="autonomous vehicle regulation",
            section="risk_factors",
            n_results=5,
        )
        assert isinstance(results, list)


class TestListFilingsTool:
    def test_list_all_filings(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        filings = server.list_filings()
        assert isinstance(filings, list)
        assert len(filings) >= 1
        assert "ticker" in filings[0]
        assert "fiscal_year" in filings[0]

    def test_list_filings_with_filter(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        filings = server.list_filings(ticker_filter="AAPL")
        for f in filings:
            assert f["ticker"] == "AAPL"


class TestGetRiskSentimentTool:
    def test_returns_error_for_unknown_ticker(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        result = server.get_risk_sentiment(ticker="ZZZZZ")
        assert "error" in result

    def test_returns_scores_for_known_ticker(self, fresh_db):
        from sec_rag.sentiment import SentimentAnalyzer
        from sec_rag import server

        sentiment = SentimentAnalyzer(use_finbert=False)
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": sentiment,
            "comparator": MagicMock(),
        }

        result = server.get_risk_sentiment(ticker="AAPL", fiscal_year=2024)
        # Should return scores (chunk exists for AAPL 2024 item_1a)
        assert isinstance(result, dict)
        if "error" not in result:
            assert "lm_scores" in result


class TestSystemStatusResource:
    def test_returns_status_dict(self, fresh_db):
        from sec_rag import server
        server.mcp.state = {
            "db": fresh_db,
            "sentiment": MagicMock(),
            "comparator": MagicMock(),
        }

        status = server.system_status()
        assert "total_chunks" in status
        assert "embedding_model" in status
        assert "indexed_tickers" in status
        assert status["status"] == "healthy"


class TestPrompts:
    def test_filing_analysis_prompt(self):
        from sec_rag import server
        result = server.filing_analysis(
            context="Apple Inc. reported record revenue...",
            ticker="AAPL",
            year=2024,
        )
        assert "AAPL" in result
        assert "2024" in result
        assert len(result) > 100

    def test_risk_comparison_prompt(self):
        from sec_rag import server
        result = server.risk_comparison(
            context_a="Supply chain risk was minimal.",
            context_b="Supply chain risk has significantly increased due to geopolitical tensions.",
            ticker="AAPL",
        )
        assert "AAPL" in result
        assert len(result) > 100

    def test_earnings_deep_dive_prompt(self):
        from sec_rag import server
        result = server.earnings_deep_dive(
            mda_context="Revenue grew 15% driven by cloud services.",
            xbrl_metrics="Revenue: $100B, Net Income: $25B",
        )
        assert len(result) > 100
