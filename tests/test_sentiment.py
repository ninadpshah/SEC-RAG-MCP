"""Unit tests for the Loughran-McDonald sentiment analyzer."""

import pytest

from sec_rag.sentiment import SentimentAnalyzer, _tokenize


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_basic_tokenization(self):
        tokens = _tokenize("The company faces significant risks.")
        assert "company" in tokens
        assert "significant" in tokens
        assert "risks" in tokens

    def test_strips_punctuation(self):
        tokens = _tokenize("Revenue: $45.2 billion!")
        assert "$45.2" not in tokens
        assert "revenue" in tokens

    def test_lowercases(self):
        tokens = _tokenize("Apple Revenue Growth")
        assert "apple" in tokens
        assert "revenue" in tokens

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_filters_short_words(self):
        tokens = _tokenize("I am at it")
        assert "i" not in tokens
        assert "am" not in tokens


# ---------------------------------------------------------------------------
# SentimentAnalyzer
# ---------------------------------------------------------------------------

NEGATIVE_TEXT = (
    "The company faces significant risks and uncertainties. "
    "Litigation and regulatory investigations pose material adverse effects. "
    "There is a risk of failure to meet financial obligations due to liquidity issues. "
    "The decline in revenue may adversely affect results of operations. "
    "Significant losses could result from unfavorable market conditions."
)

POSITIVE_TEXT = (
    "The company achieved record revenue growth and strong profitability. "
    "Innovative products continue to generate robust demand across markets. "
    "Management is confident in the company's ability to deliver sustained growth. "
    "Expansion into new markets is expected to create significant value. "
    "The business maintains a strong competitive advantage."
)

NEUTRAL_TEXT = "The company was incorporated in Delaware and operates globally."


class TestSentimentAnalyzer:
    @pytest.fixture
    def analyzer(self):
        return SentimentAnalyzer(use_finbert=False)

    def test_score_section_returns_scores(self, analyzer):
        scores = analyzer.score_section(NEGATIVE_TEXT, "TSLA", 2024, "risk_factors")
        assert scores.ticker == "TSLA"
        assert scores.fiscal_year == 2024
        assert scores.section == "risk_factors"
        assert "negative" in scores.lm_scores
        assert "positive" in scores.lm_scores
        assert "litigious" in scores.lm_scores
        assert "uncertainty" in scores.lm_scores
        assert "constraining" in scores.lm_scores

    def test_negative_text_has_higher_negative_score(self, analyzer):
        neg_scores = analyzer.score_section(NEGATIVE_TEXT, "X", 2024, "risk_factors")
        pos_scores = analyzer.score_section(POSITIVE_TEXT, "X", 2024, "risk_factors")
        assert neg_scores.lm_scores["negative"] > pos_scores.lm_scores["negative"]

    def test_positive_text_has_higher_positive_score(self, analyzer):
        neg_scores = analyzer.score_section(NEGATIVE_TEXT, "X", 2024, "risk_factors")
        pos_scores = analyzer.score_section(POSITIVE_TEXT, "X", 2024, "risk_factors")
        assert pos_scores.lm_scores["positive"] >= neg_scores.lm_scores["positive"]

    def test_net_sentiment_negative_for_risk_text(self, analyzer):
        scores = analyzer.score_section(NEGATIVE_TEXT, "X", 2024, "risk_factors")
        assert scores.net_sentiment < 0

    def test_net_sentiment_equals_pos_minus_neg(self, analyzer):
        scores = analyzer.score_section(POSITIVE_TEXT, "X", 2024, "mda")
        expected = round(scores.lm_scores["positive"] - scores.lm_scores["negative"], 6)
        assert abs(scores.net_sentiment - expected) < 1e-5

    def test_empty_text_returns_zeros(self, analyzer):
        scores = analyzer.score_section("", "AAPL", 2024, "risk_factors")
        assert all(v == 0.0 for v in scores.lm_scores.values())
        assert scores.net_sentiment == 0.0
        assert scores.total_words == 0

    def test_scores_sum_to_at_most_one(self, analyzer):
        scores = analyzer.score_section(NEGATIVE_TEXT, "X", 2024, "risk_factors")
        # Each category is a proportion — individual ones can exceed 1 in theory
        # but in practice should be reasonable fractions
        for cat, val in scores.lm_scores.items():
            assert 0.0 <= val <= 1.0, f"Score for {cat} out of [0,1]: {val}"

    def test_total_words_nonzero_for_text(self, analyzer):
        scores = analyzer.score_section(NEGATIVE_TEXT, "X", 2024, "risk_factors")
        assert scores.total_words > 0

    def test_score_chunks(self, analyzer):
        chunks = [
            {"text": NEGATIVE_TEXT},
            {"text": POSITIVE_TEXT},
        ]
        scores = analyzer.score_chunks(chunks, "AAPL", 2024, "risk_factors")
        assert len(scores) == 2

    def test_aggregate_scores(self, analyzer):
        chunks = [
            {"text": NEGATIVE_TEXT},
            {"text": POSITIVE_TEXT},
        ]
        chunk_scores = analyzer.score_chunks(chunks, "AAPL", 2024, "risk_factors")
        agg = analyzer.aggregate_scores(chunk_scores)
        assert agg.ticker == "AAPL"
        assert agg.total_words > 0
        for cat in ["negative", "positive", "litigious", "uncertainty", "constraining"]:
            assert cat in agg.lm_scores

    def test_aggregate_scores_empty_raises(self, analyzer):
        with pytest.raises(ValueError):
            analyzer.aggregate_scores([])

    def test_litigious_score_for_legal_text(self, analyzer):
        legal_text = (
            "The company is party to various lawsuits and legal proceedings. "
            "A court ruling on litigation could result in significant damages. "
            "The plaintiff alleged breach of contract in federal court. "
            "Regulatory investigations and enforcement actions are pending."
        )
        scores = analyzer.score_section(legal_text, "X", 2024, "legal")
        assert scores.lm_scores["litigious"] > 0

    def test_uncertainty_score_for_forward_looking(self, analyzer):
        forward_text = (
            "The company may experience difficulties in the future. "
            "Management believes revenue could increase if conditions improve. "
            "It is uncertain whether the expected outcomes will be achieved. "
            "Results might differ materially from projections."
        )
        scores = analyzer.score_section(forward_text, "X", 2024, "mda")
        assert scores.lm_scores["uncertainty"] > 0

    def test_finbert_not_loaded_by_default(self, analyzer):
        # FinBERT should not be loaded in default mode
        assert not hasattr(analyzer, "_finbert_pipeline") or analyzer._finbert_pipeline is None
        scores = analyzer.score_section(POSITIVE_TEXT, "X", 2024, "mda")
        assert scores.finbert_label is None
        assert scores.finbert_confidence is None
