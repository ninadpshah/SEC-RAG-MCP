"""Financial sentiment analysis.

Two complementary approaches:
  A. Loughran-McDonald (LM) dictionary — financial NLP standard since 2011.
  B. FinBERT (stretch/optional) — transformer-based, sentence-level.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from .models import SentimentScores

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Loughran-McDonald Word Lists
# ---------------------------------------------------------------------------
# These are embedded as compact sets. In production you would load the full
# LM dictionary CSV from https://sraf.nd.edu/loughranmcdonald-master-dictionary/

_LM_NEGATIVE = frozenset([
    "abandon", "abuse", "adverse", "against", "allegation", "breach", "burden",
    "cancel", "cease", "closure", "concern", "crisis", "damage", "decline",
    "default", "deficit", "delay", "deny", "depreciation", "deteriorate",
    "difficult", "dispute", "downgrade", "dropout", "erosion", "evade",
    "exceed", "exclusion", "exhaust", "fail", "failure", "falling", "fault",
    "fraud", "freeze", "harm", "hazard", "impair", "impairment", "inadequate",
    "incomplete", "increase", "ineffective", "insufficient", "interrupt",
    "investigation", "issue", "lack", "liability", "limit", "litigation",
    "loss", "material", "misconduct", "negative", "negligence", "nonperformance",
    "obsolete", "omit", "penalty", "problem", "prohibited", "reduce", "reject",
    "restrict", "risk", "shortfall", "significant", "slow", "stagnation",
    "stringent", "substantial", "terminate", "threaten", "uncertain",
    "unfavorable", "unknown", "unpredictable", "unreliable", "unstable",
    "unsuccessful", "violation", "volatile", "vulnerability", "warn", "weak",
    "weakness", "worse", "write-down", "write-off",
])

_LM_POSITIVE = frozenset([
    "accomplish", "achieve", "adequate", "advance", "advantage", "benefit",
    "best", "capable", "comply", "confident", "continue", "create", "deliver",
    "develop", "efficient", "enable", "enhance", "expand", "favorable",
    "gain", "generate", "good", "grow", "growth", "high", "improve",
    "improvement", "increase", "innovative", "invest", "leader", "leverage",
    "maintain", "maximize", "optimal", "outperform", "positive", "productivity",
    "profit", "profitability", "progress", "quality", "record", "reliable",
    "revenue", "robust", "stable", "strength", "strong", "success",
    "successful", "superior", "sustainable", "well",
])

_LM_LITIGIOUS = frozenset([
    "adjudicate", "adjudication", "alleged", "appeal", "arbitration", "claim",
    "complaint", "court", "defendant", "dispute", "enforce", "enjoin",
    "filed", "indictment", "injunction", "judgment", "judicial", "lawsuit",
    "legal", "liabilities", "litigant", "litigation", "plaintiff", "prosecute",
    "regulatory", "remand", "ruling", "settlement", "statute", "subpoena",
    "tribunal", "verdict",
])

_LM_UNCERTAINTY = frozenset([
    "abnormal", "almost", "ambiguous", "anticipate", "apparent", "approximate",
    "arguably", "assume", "believe", "conditional", "contingent", "could",
    "depend", "doubt", "estimate", "eventual", "expect", "fluctuate",
    "forecast", "given", "hope", "if", "imprecise", "indefinite", "indeterminate",
    "inexact", "intend", "likely", "may", "might", "occasional", "outcome",
    "pending", "plan", "possible", "predict", "probably", "project",
    "risk", "should", "sometime", "suggest", "tentative", "uncertain",
    "unclear", "undefined", "unexpected", "unknown", "unpredictable",
    "unspecified", "variable", "vague", "whether", "will",
])

_LM_CONSTRAINING = frozenset([
    "bind", "clause", "commitment", "compliance", "confine", "constrain",
    "constraint", "covenant", "duty", "forbid", "impose", "limit", "mandate",
    "must", "obligate", "obligation", "prohibit", "require", "requirement",
    "restrict", "restriction", "rule",
])

_CATEGORIES: dict[str, frozenset] = {
    "negative": _LM_NEGATIVE,
    "positive": _LM_POSITIVE,
    "litigious": _LM_LITIGIOUS,
    "uncertainty": _LM_UNCERTAINTY,
    "constraining": _LM_CONSTRAINING,
}


# ---------------------------------------------------------------------------
# Main analyser
# ---------------------------------------------------------------------------

class SentimentAnalyzer:
    """Computes Loughran-McDonald sentiment scores, with optional FinBERT."""

    def __init__(self, use_finbert: bool = False) -> None:
        self._finbert = None
        self._finbert_tokenizer = None
        if use_finbert:
            self._load_finbert()

    def _load_finbert(self) -> None:
        try:
            from transformers import pipeline
            self._finbert_pipeline = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                top_k=None,
            )
            logger.info("FinBERT loaded successfully")
        except Exception as exc:
            logger.warning("FinBERT load failed (%s). Using LM-only mode.", exc)
            self._finbert_pipeline = None

    def score_section(
        self,
        text: str,
        ticker: str,
        fiscal_year: int,
        section: str,
    ) -> SentimentScores:
        """Compute LM sentiment scores for a text section.

        Args:
            text: Raw section text.
            ticker: Ticker symbol for output labeling.
            fiscal_year: Fiscal year for output labeling.
            section: Section name (e.g. "risk_factors").

        Returns:
            SentimentScores pydantic model.
        """
        words = _tokenize(text)
        total = len(words)

        if total == 0:
            return SentimentScores(
                ticker=ticker,
                fiscal_year=fiscal_year,
                section=section,
                lm_scores={k: 0.0 for k in _CATEGORIES},
                net_sentiment=0.0,
                total_words=0,
            )

        lm_scores: dict[str, float] = {}
        for cat, word_set in _CATEGORIES.items():
            count = sum(1 for w in words if w in word_set)
            lm_scores[cat] = round(count / total, 6)

        net = round(lm_scores["positive"] - lm_scores["negative"], 6)

        finbert_label: Optional[str] = None
        finbert_conf: Optional[float] = None

        if hasattr(self, "_finbert_pipeline") and self._finbert_pipeline is not None:
            try:
                # FinBERT works best on short paragraphs — use first 512 chars
                result = self._finbert_pipeline(text[:512])
                if result and result[0]:
                    best = max(result[0], key=lambda x: x["score"])
                    finbert_label = best["label"]
                    finbert_conf = round(best["score"], 4)
            except Exception as exc:
                logger.debug("FinBERT inference failed: %s", exc)

        return SentimentScores(
            ticker=ticker,
            fiscal_year=fiscal_year,
            section=section,
            lm_scores=lm_scores,
            net_sentiment=net,
            total_words=total,
            finbert_label=finbert_label,
            finbert_confidence=finbert_conf,
        )

    def score_chunks(
        self,
        chunks: list[dict],
        ticker: str,
        fiscal_year: int,
        section: str,
    ) -> list[SentimentScores]:
        """Score a list of text chunks individually."""
        return [
            self.score_section(c.get("text", ""), ticker, fiscal_year, section)
            for c in chunks
        ]

    def aggregate_scores(self, scores: list[SentimentScores]) -> SentimentScores:
        """Average sentiment scores across multiple chunks."""
        if not scores:
            raise ValueError("No scores to aggregate")

        total_words = sum(s.total_words for s in scores)
        cats = list(_CATEGORIES.keys())
        agg_lm: dict[str, float] = {}
        for cat in cats:
            if total_words > 0:
                weighted = sum(s.lm_scores[cat] * s.total_words for s in scores)
                agg_lm[cat] = round(weighted / total_words, 6)
            else:
                agg_lm[cat] = 0.0

        net = round(agg_lm.get("positive", 0.0) - agg_lm.get("negative", 0.0), 6)

        return SentimentScores(
            ticker=scores[0].ticker,
            fiscal_year=scores[0].fiscal_year,
            section=scores[0].section,
            lm_scores=agg_lm,
            net_sentiment=net,
            total_words=total_words,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase tokenizer — strip punctuation, return word list."""
    return re.findall(r"\b[a-z]{2,}\b", text.lower())
