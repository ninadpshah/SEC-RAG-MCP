"""Structure-aware chunker for 10-K filing sections.

Rules (from the plan):
  1. Never split across 10-K Item boundaries.
  2. Chunk by structural elements within sections.
  3. Target 512–1024 tokens per chunk.
  4. Keep tables intact with headers.
  5. Prepend metadata to chunk text before embedding (10-20% precision gain).
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional

from .config import CHUNK_SIZE, CHUNK_OVERLAP
from .models import ChunkMetadata, DocumentChunk, ParsedSection

logger = logging.getLogger(__name__)

# Approximate tokens per word (conservative for financial text)
WORDS_PER_TOKEN = 0.75


def _word_count(text: str) -> int:
    return len(text.split())


def _approx_tokens(text: str) -> int:
    return int(_word_count(text) / WORDS_PER_TOKEN)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def chunk_section(
    section: ParsedSection,
    ticker: str,
    company_name: str,
    cik: str,
    filing_type: str,
    filing_date: str,
    fiscal_year: int,
    accession_number: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split a parsed section into overlapping chunks with rich metadata.

    For tables (element_type == "table"), keep each table intact as one chunk.
    For narrative text, split by paragraphs and then by size.
    """
    text = section.raw_text.strip()
    if not text:
        return []

    if section.element_type == "table":
        raw_chunks = _chunk_tables(text)
    else:
        raw_chunks = _chunk_paragraphs(text, chunk_size, chunk_overlap)

    chunks: list[DocumentChunk] = []
    total = len(raw_chunks)

    for idx, chunk_text in enumerate(raw_chunks):
        meta = ChunkMetadata(
            ticker=ticker,
            company_name=company_name,
            cik=cik,
            filing_type=filing_type,
            filing_date=filing_date,
            fiscal_year=fiscal_year,
            accession_number=accession_number,
            section=section.section_key,
            section_display=section.section_display,
            chunk_index=idx,
            total_chunks=total,
            element_type=section.element_type,
            word_count=_word_count(chunk_text),
            has_financial_figures=_has_financial_figures(chunk_text),
            mentions_litigation=_mentions_keyword(chunk_text, ["litigation", "lawsuit", "legal proceeding", "court"]),
            mentions_regulation=_mentions_keyword(chunk_text, ["regulation", "regulatory", "compliance", "law", "rule"]),
            key_topics=_extract_key_topics(chunk_text),
        )

        prefix = _build_metadata_prefix(meta)
        embed_text = f"{prefix}\n{chunk_text}"

        chunk_id = _make_chunk_id(ticker, fiscal_year, section.section_key, idx)

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                embed_text=embed_text,
                metadata=meta,
            )
        )

    return chunks


# ---------------------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------------------

def _chunk_paragraphs(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text by paragraphs, then merge small ones, then split large ones."""
    # Split on double newlines or sentence boundaries
    paragraphs = re.split(r"\n{2,}", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks: list[str] = []
    current_tokens = 0
    current_parts: list[str] = []

    for para in paragraphs:
        para_tokens = _approx_tokens(para)

        if para_tokens > chunk_size:
            # Flush current buffer first
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_tokens = 0
            # Split the oversized paragraph by sentences
            sub_chunks = _split_by_sentences(para, chunk_size, chunk_overlap)
            chunks.extend(sub_chunks)
            continue

        if current_tokens + para_tokens > chunk_size and current_parts:
            chunks.append(" ".join(current_parts))
            # Overlap: keep last paragraph for context
            overlap_parts = current_parts[-1:] if current_parts else []
            current_parts = overlap_parts
            current_tokens = sum(_approx_tokens(p) for p in current_parts)

        current_parts.append(para)
        current_tokens += para_tokens

    if current_parts:
        chunks.append(" ".join(current_parts))

    return [c for c in chunks if len(c.strip()) > 50]


def _split_by_sentences(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split oversized text by sentences with overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = _approx_tokens(sent)
        if current_tokens + sent_tokens > chunk_size and current:
            chunks.append(" ".join(current))
            # Keep last sentence as overlap
            overlap = current[-1:]
            current = overlap
            current_tokens = sum(_approx_tokens(s) for s in current)
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def _chunk_tables(text: str) -> list[str]:
    """Split text containing Markdown tables — keep each table as one chunk."""
    tables: list[str] = []
    current_lines: list[str] = []
    in_table = False

    for line in text.splitlines():
        if "|" in line:
            in_table = True
            current_lines.append(line)
        else:
            if in_table and current_lines:
                tables.append("\n".join(current_lines))
                current_lines = []
                in_table = False
            if line.strip():
                current_lines.append(line)

    if current_lines:
        tables.append("\n".join(current_lines))

    return [t for t in tables if len(t.strip()) > 20]


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _build_metadata_prefix(meta: ChunkMetadata) -> str:
    """Build the metadata prefix prepended before embedding."""
    return (
        f"[Ticker: {meta.ticker}] "
        f"[Year: {meta.fiscal_year}] "
        f"[Section: {meta.section_display}] "
        f"[Filing: {meta.filing_type}]"
    )


def _has_financial_figures(text: str) -> bool:
    return bool(re.search(r"[\$\£\€]\s*\d|[\d,]+\s*(?:million|billion|thousand|%)", text, re.IGNORECASE))


def _mentions_keyword(text: str, keywords: list[str]) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in keywords)


def _extract_key_topics(text: str) -> str:
    """Simple heuristic: extract 5 most repeated noun-ish words."""
    words = re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", text)
    freq: dict[str, int] = {}
    stopwords = {"The", "This", "These", "That", "Such", "With", "From", "When", "Which", "Their"}
    for w in words:
        if w not in stopwords:
            freq[w] = freq.get(w, 0) + 1
    top = sorted(freq, key=lambda k: freq[k], reverse=True)[:5]
    return ", ".join(top)


def _make_chunk_id(ticker: str, fiscal_year: int, section: str, idx: int) -> str:
    raw = f"{ticker}-{fiscal_year}-{section}-{idx}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]
