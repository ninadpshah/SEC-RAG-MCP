"""Pydantic models for tool inputs/outputs and internal data structures."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Chunk / Document models
# ---------------------------------------------------------------------------

class ChunkMetadata(BaseModel):
    """Rich metadata stored alongside each embedding in ChromaDB."""

    # Filing-level
    ticker: str
    company_name: str
    cik: str
    filing_type: str = "10-K"
    filing_date: str  # ISO date string e.g. "2024-11-01"
    fiscal_year: int
    accession_number: str = ""

    # Chunk-level
    section: str           # item_1 | item_1a | item_3 | item_7 | item_8
    section_display: str
    chunk_index: int
    total_chunks: int
    element_type: str = "narrative"   # narrative | table | list
    word_count: int = 0

    # Extracted attributes
    has_financial_figures: bool = False
    mentions_litigation: bool = False
    mentions_regulation: bool = False
    key_topics: str = ""


class DocumentChunk(BaseModel):
    """A single chunk ready for embedding and storage."""

    chunk_id: str
    text: str               # raw text (no metadata prefix)
    embed_text: str         # text with metadata prefix for embedding
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Filing-level models
# ---------------------------------------------------------------------------

class FilingInfo(BaseModel):
    """Summary info about an ingested filing."""

    ticker: str
    company_name: str
    cik: str
    filing_type: str
    filing_date: str
    fiscal_year: int
    accession_number: str
    sections_ingested: list[str]
    total_chunks: int


class ParsedSection(BaseModel):
    """A parsed 10-K section."""

    section_key: str
    section_display: str
    raw_text: str
    element_type: str = "narrative"


# ---------------------------------------------------------------------------
# Tool input / output models
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    """A single retrieval result returned to the MCP client."""

    chunk_id: str
    text: str
    score: float
    ticker: str
    company_name: str
    filing_date: str
    fiscal_year: int
    section: str
    section_display: str
    element_type: str


class SearchFilingsInput(BaseModel):
    query: str = Field(..., description="Natural-language search query")
    n_results: int = Field(10, ge=1, le=50, description="Number of results to return")
    ticker_filter: Optional[str] = Field(None, description="Filter results to this ticker symbol")
    year_filter: Optional[int] = Field(None, description="Filter results to this fiscal year")
    section_filter: Optional[str] = Field(
        None,
        description=(
            "Filter to section: item_1, item_1a, item_3, item_7, item_8, "
            "risk_factors, mda, business, legal, financials"
        ),
    )
