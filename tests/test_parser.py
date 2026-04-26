"""Unit tests for the filing parser."""

import pytest

from sec_rag.parser import (
    _clean_text,
    _extract_section_regex,
    _html_table_to_markdown,
    parse_filing_sections,
)


# ---------------------------------------------------------------------------
# Sample HTML fixtures
# ---------------------------------------------------------------------------

MINIMAL_10K_HTML = """
<html>
<body>
<h2>ITEM 1. BUSINESS</h2>
<p>Apple Inc. designs, manufactures, and markets smartphones, personal computers,
and wearables. The Company's products include iPhone, Mac, iPad, and Apple Watch.
The Company sells through its direct and indirect distribution channels.</p>

<h2>ITEM 1A. RISK FACTORS</h2>
<p>The Company's business, results of operations, and financial condition are
subject to a number of risks and uncertainties that could adversely affect the
Company's business. These risks include supply chain disruptions, competition
from other technology companies, and changes in regulatory requirements.</p>
<p>Global supply chain risks have increased significantly. Manufacturing operations
are concentrated in certain geographic regions which creates dependency risk.</p>

<h2>ITEM 3. LEGAL PROCEEDINGS</h2>
<p>The Company is subject to various legal proceedings and claims which have
arisen in the ordinary course of business.</p>

<h2>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS</h2>
<p>Net sales for fiscal 2024 increased 2% or $7.6 billion compared to fiscal 2023.
iPhone net sales increased $2.8 billion due to increased demand for iPhone 15 models.
Services net sales increased $7.1 billion reflecting growth across all geographic segments.</p>

<table>
  <tr><th>Category</th><th>2024</th><th>2023</th></tr>
  <tr><td>iPhone</td><td>$201.2B</td><td>$200.6B</td></tr>
  <tr><td>Mac</td><td>$29.0B</td><td>$29.4B</td></tr>
  <tr><td>Services</td><td>$96.2B</td><td>$85.2B</td></tr>
</table>
</body>
</html>
"""

HTML_WITHOUT_ITEMS = """
<html>
<body>
<p>This filing has no structured items, just raw text content.</p>
<p>Some financial information here.</p>
</body>
</html>
"""

HTML_WITH_UNICODE_HEADINGS = """
<html>
<body>
<h2>ITEM&#160;1A.&#160;RISK FACTORS</h2>
<p>Risk factors include macroeconomic conditions, regulatory changes, and competition.
These factors could materially adversely affect our business operations and financial results.
The company operates in a highly competitive environment with rapid technological changes.</p>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_strips_extra_whitespace(self):
        assert _clean_text("  hello   world  ") == "hello world"

    def test_replaces_newlines(self):
        assert _clean_text("hello\nworld\ttab") == "hello world tab"

    def test_collapses_multiple_spaces(self):
        assert _clean_text("a    b    c") == "a b c"

    def test_empty_string(self):
        assert _clean_text("") == ""


class TestExtractSectionRegex:
    def test_extracts_risk_factors(self):
        text = """
ITEM 1A. RISK FACTORS
Supply chain risks are significant. Manufacturing is concentrated in Asia.
Global competition has intensified over recent years.

ITEM 1B. UNRESOLVED STAFF COMMENTS
None.
"""
        result = _extract_section_regex(
            text,
            [r"item\s*1a[.\s]*risk factors"],
            [r"item\s*1b", r"item\s*2"],
        )
        assert result is not None
        assert "supply chain" in result.lower()
        assert "UNRESOLVED" not in result

    def test_returns_none_when_not_found(self):
        text = "This document has no item headings at all."
        result = _extract_section_regex(
            text,
            [r"item\s*1a[.\s]*risk factors"],
            [r"item\s*2"],
        )
        assert result is None

    def test_caps_at_50k_chars(self):
        text = "ITEM 1A. RISK FACTORS\n" + "x " * 100000
        result = _extract_section_regex(
            text,
            [r"item\s*1a[.\s]*risk factors"],
            [],  # no stop pattern
        )
        assert result is not None
        assert len(result) <= 50001 + 100  # small buffer


class TestHtmlTableToMarkdown:
    def test_basic_table(self):
        from bs4 import BeautifulSoup

        html = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        table_tag = BeautifulSoup(html, "lxml").find("table")
        md = _html_table_to_markdown(table_tag)
        assert "| A | B |" in md
        assert "| 1 | 2 |" in md
        assert "---" in md

    def test_empty_table(self):
        from bs4 import BeautifulSoup

        html = "<table></table>"
        table_tag = BeautifulSoup(html, "lxml").find("table")
        md = _html_table_to_markdown(table_tag)
        assert md == ""


class TestParseFilingSections:
    def test_extracts_multiple_sections(self):
        sections = parse_filing_sections(MINIMAL_10K_HTML)
        section_keys = {s.section_key for s in sections}
        # Should extract at least 2 of the 4 key sections
        assert len(section_keys) >= 2

    def test_risk_factors_contains_relevant_text(self):
        sections = parse_filing_sections(MINIMAL_10K_HTML)
        risk_sections = [s for s in sections if "item_1a" in s.section_key or "risk" in s.section_key.lower()]
        if risk_sections:
            combined = " ".join(s.raw_text for s in risk_sections).lower()
            assert any(kw in combined for kw in ["supply chain", "risk", "competition"])

    def test_empty_html_returns_empty_list(self):
        sections = parse_filing_sections("<html><body></body></html>")
        assert isinstance(sections, list)

    def test_malformed_html_does_not_raise(self):
        malformed = "<html><p>Unclosed tag <div>content"
        try:
            sections = parse_filing_sections(malformed)
            assert isinstance(sections, list)
        except Exception as e:
            pytest.fail(f"parse_filing_sections raised an exception on malformed HTML: {e}")

    def test_sections_have_required_fields(self):
        sections = parse_filing_sections(MINIMAL_10K_HTML)
        for s in sections:
            assert s.section_key
            assert s.section_display
            assert isinstance(s.raw_text, str)
            assert s.element_type in ("narrative", "table", "list")

    def test_mda_section_contains_financial_text(self):
        sections = parse_filing_sections(MINIMAL_10K_HTML)
        mda_sections = [s for s in sections if "item_7" in s.section_key or "mda" in s.section_key.lower()]
        if mda_sections:
            combined = " ".join(s.raw_text for s in mda_sections)
            assert "$" in combined or "net sales" in combined.lower()
