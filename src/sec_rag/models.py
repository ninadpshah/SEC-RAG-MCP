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


class SearchBySectionInput(BaseModel):
    query: str
    section: str = Field(
        ...,
        description=(
            "Section to search in: risk_factors, mda, business, legal, financials "
            "(or item_1a, item_7, item_8, etc.)"
        ),
    )
    ticker: Optional[str] = None
    n_results: int = Field(10, ge=1, le=50)


class IngestFilingInput(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol, e.g. AAPL")
    year: Optional[int] = Field(None, description="Fiscal year. If None, ingest most recent.")
    filing_type: str = Field("10-K", description="Filing type, currently only 10-K supported")


class CompareFilingsInput(BaseModel):
    ticker: str
    section: str = Field(
        ...,
        description="Section to compare: risk_factors, mda, business, legal",
    )
    year1: int
    year2: int


class RiskSentimentInput(BaseModel):
    ticker: str
    fiscal_year: Optional[int] = Field(None, description="Year to analyze. Defaults to most recent.")
    return_breakdown: bool = Field(False, description="Return per-chunk sentiment breakdown")


# ---------------------------------------------------------------------------
# Analytics output models
# ---------------------------------------------------------------------------

class SentimentScores(BaseModel):
    """Loughran-McDonald sentiment scores for a document section."""

    ticker: str
    fiscal_year: int
    section: str
    lm_scores: dict[str, float]
    net_sentiment: float
    total_words: int
    finbert_label: Optional[str] = None
    finbert_confidence: Optional[float] = None


class FilingComparison(BaseModel):
    """Year-over-year comparison result."""

    ticker: str
    section: str
    year1: int
    year2: int
    cosine_similarity: float
    change_magnitude: str   # low | moderate | high | very_high
    sentiment_delta: dict[str, float]
    chunks_added: int
    chunks_removed: int
    new_risk_topics: list[str]
    removed_risk_topics: list[str]


class XBRLMetrics(BaseModel):
    """Structured financial metrics from XBRL data."""

    ticker: str
    fiscal_year: int
    revenue: Optional[float] = None
    net_income: Optional[float] = None
    eps_basic: Optional[float] = None
    eps_diluted: Optional[float] = None
    total_assets: Optional[float] = None
    total_liabilities: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    raw: dict[str, Any] = Field(default_factory=dict)
