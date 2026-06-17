"""Year-over-year filing comparison.

Inspired by the "Lazy Prices" paper (Cohen, Malloy & Nguyen, 2018):
companies that materially changed their filing language experienced negative
subsequent returns — the signal earned ~22% annually.

Computes:
  - Cosine similarity between section embeddings across years
  - Sentiment delta (Loughran-McDonald)
  - Added/removed chunk detection
  - Topic change detection
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .models import FilingComparison, SentimentScores
from .sentiment import SentimentAnalyzer

logger = logging.getLogger(__name__)


class FilingComparator:
    """Compares the same section of a company's 10-K across two fiscal years."""

    def __init__(self, vectordb, sentiment_analyzer: Optional[SentimentAnalyzer] = None) -> None:
        self._db = vectordb
        self._sentiment = sentiment_analyzer or SentimentAnalyzer()

    def compare(
        self,
        ticker: str,
        section: str,
        year1: int,
        year2: int,
    ) -> FilingComparison:
        """Run a full YoY comparison.

        Args:
            ticker: Stock ticker symbol.
            section: Section alias (e.g. "risk_factors", "mda").
            year1: Earlier fiscal year.
            year2: Later fiscal year.

        Returns:
            FilingComparison with similarity score, sentiment delta, and topic changes.
        """
        chunks1 = self._db.get_chunks_for_section(ticker, year1, section)
        chunks2 = self._db.get_chunks_for_section(ticker, year2, section)

        if not chunks1 or not chunks2:
            logger.warning(
                "Missing chunks for comparison: %s %s %s/%s (found %d/%d)",
                ticker, section, year1, year2, len(chunks1), len(chunks2),
            )

        # 1. Cosine similarity between section-level embeddings
        cosine_sim = _compute_section_similarity(chunks1, chunks2)

        # 2. Sentiment delta
        text1 = " ".join(c["text"] for c in chunks1)
        text2 = " ".join(c["text"] for c in chunks2)
        scores1 = self._sentiment.score_section(text1, ticker, year1, section)
        scores2 = self._sentiment.score_section(text2, ticker, year2, section)
        sentiment_delta = {
            k: round(scores2.lm_scores.get(k, 0.0) - scores1.lm_scores.get(k, 0.0), 6)
            for k in scores1.lm_scores
        }

        # 3. Added / removed chunk detection (fuzzy by text overlap)
        added, removed = _detect_chunk_changes(chunks1, chunks2)

        # 4. Topic changes
        new_topics = _detect_new_topics(chunks1, chunks2)
        removed_topics = _detect_new_topics(chunks2, chunks1)

        change_magnitude = _classify_change(cosine_sim)

        return FilingComparison(
            ticker=ticker.upper(),
            section=section,
            year1=year1,
            year2=year2,
            cosine_similarity=round(cosine_sim, 4),
            change_magnitude=change_magnitude,
            sentiment_delta=sentiment_delta,
            chunks_added=len(added),
            chunks_removed=len(removed),
            new_risk_topics=new_topics[:10],
            removed_risk_topics=removed_topics[:10],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_section_similarity(chunks1: list[dict], chunks2: list[dict]) -> float:
    """Compute cosine similarity between two sections using stored embeddings.

    Falls back to term-overlap Jaccard if embeddings are unavailable.
    """
    emb1 = [c["embedding"] for c in chunks1 if c.get("embedding") is not None]
    emb2 = [c["embedding"] for c in chunks2 if c.get("embedding") is not None]

    if emb1 and emb2:
        # Average pool section embeddings
        vec1 = np.mean(emb1, axis=0)
        vec2 = np.mean(emb2, axis=0)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 > 0 and norm2 > 0:
            return float(np.dot(vec1, vec2) / (norm1 * norm2))

    # Fallback: Jaccard overlap on word sets
    words1 = set(" ".join(c["text"] for c in chunks1).lower().split())
    words2 = set(" ".join(c["text"] for c in chunks2).lower().split())
    if not words1 and not words2:
        return 1.0
    intersection = words1 & words2
    union = words1 | words2
    return len(intersection) / len(union) if union else 0.0


def _detect_chunk_changes(
    chunks1: list[dict], chunks2: list[dict], similarity_threshold: float = 0.7
) -> tuple[list[dict], list[dict]]:
    """Identify chunks added in year2 and removed from year1.

    Uses word overlap as a fast proxy for embedding similarity.
    """
    def chunk_words(c: dict) -> frozenset:
        return frozenset(c.get("text", "").lower().split())

    sets1 = [chunk_words(c) for c in chunks1]
    sets2 = [chunk_words(c) for c in chunks2]

    def _has_match(chunk_words_set: frozenset, pool: list[frozenset]) -> bool:
        for other in pool:
            if not other:
                continue
            overlap = len(chunk_words_set & other) / max(len(chunk_words_set | other), 1)
            if overlap >= similarity_threshold:
                return True
        return False

    added = [chunks2[i] for i, s in enumerate(sets2) if not _has_match(s, sets1)]
    removed = [chunks1[i] for i, s in enumerate(sets1) if not _has_match(s, sets2)]
    return added, removed


def _detect_new_topics(
    source_chunks: list[dict], target_chunks: list[dict], min_freq: int = 2
) -> list[str]:
    """Find capitalized noun phrases that appear in target but not source."""
    import re

    def extract_phrases(chunks: list[dict]) -> dict[str, int]:
        freq: dict[str, int] = {}
        for c in chunks:
            for phrase in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", c.get("text", "")):
                if len(phrase) > 4:
                    freq[phrase] = freq.get(phrase, 0) + 1
        return freq

    src_phrases = extract_phrases(source_chunks)
    tgt_phrases = extract_phrases(target_chunks)

    new = [
        phrase for phrase, count in tgt_phrases.items()
        if count >= min_freq and phrase not in src_phrases
    ]
    return sorted(new, key=lambda p: tgt_phrases[p], reverse=True)


def _classify_change(cosine_similarity: float) -> str:
    if cosine_similarity >= 0.95:
        return "low"
    elif cosine_similarity >= 0.85:
        return "moderate"
    elif cosine_similarity >= 0.70:
        return "high"
    else:
        return "very_high"
