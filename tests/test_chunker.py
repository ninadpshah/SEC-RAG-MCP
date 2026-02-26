"""Unit tests for the structure-aware chunker."""

import pytest

from sec_rag.chunker import (
    _approx_tokens,
    _chunk_paragraphs,
    _chunk_tables,
    _has_financial_figures,
    _mentions_keyword,
    chunk_section,
)
from sec_rag.models import ParsedSection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_section(text: str, key: str = "item_1a", element_type: str = "narrative") -> ParsedSection:
    return ParsedSection(
        section_key=key,
        section_display="Item 1A - Risk Factors",
        raw_text=text,
        element_type=element_type,
    )


def _make_kwargs():
    return dict(
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        filing_type="10-K",
        filing_date="2024-11-01",
        fiscal_year=2024,
        accession_number="0000320193-24-000123",
    )


# ---------------------------------------------------------------------------
# Token approximation
# ---------------------------------------------------------------------------

def test_approx_tokens_empty():
    assert _approx_tokens("") == 0


def test_approx_tokens_reasonable():
    text = " ".join(["word"] * 100)
    tokens = _approx_tokens(text)
    # 100 words * (1/0.75) ≈ 133 tokens
    assert 120 < tokens < 150


# ---------------------------------------------------------------------------
# Paragraph chunking
# ---------------------------------------------------------------------------

def test_chunk_paragraphs_basic():
    para = "This is a test sentence. " * 20
    text = "\n\n".join([para] * 5)
    chunks = _chunk_paragraphs(text, chunk_size=512, chunk_overlap=50)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert len(chunk.strip()) > 0


def test_chunk_paragraphs_very_short_section():
    text = "Short text."
    chunks = _chunk_paragraphs(text, chunk_size=512, chunk_overlap=50)
    # Too short to pass the 50-char filter — should return empty
    assert chunks == []


def test_chunk_paragraphs_long_single_paragraph():
    """A single very long paragraph should be split by sentences."""
    text = "The company faces significant risks. " * 200
    chunks = _chunk_paragraphs(text, chunk_size=256, chunk_overlap=25)
    assert len(chunks) >= 2


def test_chunk_paragraphs_preserves_content():
    """No text should be silently dropped."""
    paras = [f"Paragraph {i}: " + "word " * 50 for i in range(10)]
    text = "\n\n".join(paras)
    chunks = _chunk_paragraphs(text, chunk_size=512, chunk_overlap=50)
    combined = " ".join(chunks)
    # Every paragraph number should appear somewhere
    for i in range(10):
        assert f"Paragraph {i}" in combined


# ---------------------------------------------------------------------------
# Table chunking
# ---------------------------------------------------------------------------

def test_chunk_tables_basic():
    table = "| Year | Revenue |\n|------|--------|\n| 2024 | $100B |\n| 2023 | $90B |"
    chunks = _chunk_tables(table)
    assert len(chunks) == 1
    assert "Revenue" in chunks[0]


def test_chunk_tables_multiple():
    table1 = "| A | B |\n|---|---|\n| 1 | 2 |"
    table2 = "| C | D |\n|---|---|\n| 3 | 4 |"
    text = table1 + "\n\nSome narrative text\n\n" + table2
    chunks = _chunk_tables(text)
    assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def test_has_financial_figures_dollar():
    assert _has_financial_figures("Revenue increased to $45.2 billion")


def test_has_financial_figures_percentage():
    assert _has_financial_figures("Gross margin improved to 42%")


def test_has_financial_figures_negative():
    assert not _has_financial_figures("The company operates globally")


def test_mentions_keyword_positive():
    assert _mentions_keyword("A lawsuit was filed against the company", ["lawsuit", "litigation"])


def test_mentions_keyword_negative():
    assert not _mentions_keyword("Revenue grew by 15% year over year", ["lawsuit", "litigation"])


# ---------------------------------------------------------------------------
# Full chunk_section integration
# ---------------------------------------------------------------------------

def test_chunk_section_returns_chunks():
    text = "\n\n".join([
        "The company faces supply chain risks in its primary manufacturing locations. " * 5,
        "Regulatory changes in key markets could affect operations significantly. " * 5,
        "Competition from large technology firms presents ongoing challenges. " * 5,
    ])
    section = _make_section(text)
    chunks = chunk_section(section, **_make_kwargs())
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata.ticker == "AAPL"
        assert chunk.metadata.fiscal_year == 2024
        assert chunk.metadata.section == "item_1a"
        assert len(chunk.embed_text) > len(chunk.text)  # prefix was added


def test_chunk_section_metadata_prefix():
    text = "The company faces significant regulatory risks. " * 30
    section = _make_section(text)
    chunks = chunk_section(section, **_make_kwargs())
    assert chunks
    # Prefix should contain ticker and year
    assert "[Ticker: AAPL]" in chunks[0].embed_text
    assert "[Year: 2024]" in chunks[0].embed_text


def test_chunk_section_empty_returns_empty():
    section = _make_section("")
    chunks = chunk_section(section, **_make_kwargs())
    assert chunks == []


def test_chunk_section_table_element_type():
    table_text = "| Revenue | $100B |\n|---------|-------|\n| Costs | $60B |"
    section = _make_section(table_text, element_type="table")
    chunks = chunk_section(section, **_make_kwargs())
    if chunks:
        assert all(c.metadata.element_type == "table" for c in chunks)


def test_chunk_section_unique_ids():
    text = "\n\n".join(["Risk text sentence. " * 20] * 10)
    section = _make_section(text)
    chunks = chunk_section(section, **_make_kwargs())
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"
