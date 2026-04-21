"""10-K filing HTML parser.

Extraction strategy (in order of preference):
  1. sec-parser library (preferred — handles modern SEC HTML)
  2. Regex-based heading detection (fallback for older filings)
  3. BeautifulSoup heading detection (last resort)
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Optional

from bs4 import BeautifulSoup, Tag

from .models import ParsedSection

logger = logging.getLogger(__name__)

# A slice shorter than this is a table-of-contents entry, not the real section.
MIN_SECTION_CHARS = 200

# ---------------------------------------------------------------------------
# Section target configuration
# ---------------------------------------------------------------------------

# Element types carrying no section content. The TOC types matter most: their
# text ("Item 1A. Risk Factors 5 Item 1B. ...") matches every heading pattern.
_SKIP_ELEMENT_TYPES: frozenset[str] = frozenset({
    "TableOfContentsElement",
    "IntroductorySectionElement",
    "PageHeaderElement",
    "PageNumberElement",
    "IrrelevantElement",
    "EmptyElement",
    "ImageElement",
})

def _item_heading(*items: str) -> str:
    r"""Anchored regex for a 10-K item heading, e.g. 'PART II \u2014 ITEM 7.'.

    Matched against individual heading elements only, so it can key off the item
    number alone. That matters: issuers style headings inconsistently and the
    parser sees them pre-split (MSFT's Item 1A arrives as 'ITEM 1A. RIS'), which
    no title-based pattern can match. The trailing \b keeps 'item 1' from
    swallowing 'item 1a'.
    """
    return r"^\s*(?:part\s+[ivx]+\s*[.\-\u2013\u2014]?\s*)?item\s*(?:" + "|".join(items) + r")\b"


TARGET_SECTIONS: dict[str, dict] = {
    "item_1": {
        "display": "Item 1 - Business",
        "patterns": [
            r"item\s*1[.\s]*(?:business|description of business)",
        ],
        "stop_patterns": [r"item\s*1a", r"item\s*2"],
        "heading": _item_heading("1"),
        "heading_stop": _item_heading("1a", "2"),
    },
    "item_1a": {
        "display": "Item 1A - Risk Factors",
        "patterns": [r"item\s*1a[.\s]*risk factors"],
        "stop_patterns": [r"item\s*1b", r"item\s*2"],
        "heading": _item_heading("1a"),
        "heading_stop": _item_heading("1b", "2"),
    },
    "item_3": {
        "display": "Item 3 - Legal Proceedings",
        "patterns": [r"item\s*3[.\s]*legal proceedings"],
        "stop_patterns": [r"item\s*4"],
        "heading": _item_heading("3"),
        "heading_stop": _item_heading("4"),
    },
    "item_7": {
        "display": "Item 7 - Management's Discussion and Analysis",
        "patterns": [
            r"item\s*7[.\s]*management['\u2019]?s discussion",
            r"item\s*7[.\s]*management discussion",
        ],
        "stop_patterns": [r"item\s*7a", r"item\s*8"],
        "heading": _item_heading("7"),
        "heading_stop": _item_heading("7a", "8"),
    },
    "item_8": {
        "display": "Item 8 - Financial Statements",
        "patterns": [r"item\s*8[.\s]*financial statements"],
        "stop_patterns": [r"item\s*9"],
        "heading": _item_heading("8"),
        "heading_stop": _item_heading("9"),
    },
}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_filing_sections(html: str) -> list[ParsedSection]:
    """Parse an SEC 10-K HTML filing and extract key sections.

    Tries sec-parser first, falls back to regex/BS4 if needed.
    """
    sections: list[ParsedSection] = []

    # Try sec-parser (best quality)
    try:
        sections = _parse_with_sec_parser(html)
        if sections:
            logger.debug("Parsed %d sections with sec-parser", len(sections))
            return sections
    except Exception as exc:
        logger.debug("sec-parser failed, falling back: %s", exc)

    # Fall back to regex + BS4 extraction
    sections = _parse_with_regex(html)
    if sections:
        logger.debug("Parsed %d sections with regex/BS4 fallback", len(sections))
        return sections

    logger.warning("All parsing strategies failed; returning empty section list")
    return []


# ---------------------------------------------------------------------------
# Strategy 1: sec-parser
# ---------------------------------------------------------------------------

def _parse_with_sec_parser(html: str) -> list[ParsedSection]:
    """Use the sec-parser library to extract structured sections.

    sec-parser only ships a 10-Q parser, whose top-section classifier rejects
    10-K-only items (1A, 7, 8) with a UserWarning and demotes them to plain
    TitleElements. We therefore use it purely as an HTML→semantic-element
    segmenter and do the 10-K section slicing ourselves — which is still far
    more reliable than raw text regex, because element boundaries are clean and
    the table of contents is a distinctly typed element we can drop outright.
    """
    import sec_parser as sp

    with warnings.catch_warnings():
        # "Invalid section type for part1item1a. Defaulting to InvalidTopSectionIn10Q."
        warnings.simplefilter("ignore", UserWarning)
        elements = sp.Edgar10QParser().parse(html)

    body = [e for e in elements if type(e).__name__ not in _SKIP_ELEMENT_TYPES]
    if not body:
        return []

    sections: list[ParsedSection] = []
    for section_key, meta in TARGET_SECTIONS.items():
        start, stop = _find_element_span(body, meta["heading"], meta["heading_stop"])
        if start is None:
            continue

        span = body[start + 1:stop]
        narrative = "\n\n".join(
            _clean_text(e.text) for e in span
            if not isinstance(e, sp.TableElement) and e.text.strip()
        )
        if len(narrative.strip()) <= MIN_SECTION_CHARS:
            continue

        sections.append(
            ParsedSection(
                section_key=section_key,
                section_display=meta["display"],
                raw_text=narrative,
                element_type="narrative",
            )
        )

        # Tables belong to the section they appear in — unlike the regex
        # fallback, which can only grab every table in the document.
        if section_key in ("item_7", "item_8"):
            tables = [
                md for md in (
                    _table_to_markdown(e) for e in span if isinstance(e, sp.TableElement)
                ) if md and len(md) > 50
            ][:20]
            if tables:
                sections.append(
                    ParsedSection(
                        section_key=section_key + "_tables",
                        section_display=meta["display"] + " (Tables)",
                        raw_text="\n\n".join(tables),
                        element_type="table",
                    )
                )

    return sections


def _find_element_span(
    elements: list,
    start_pattern: str,
    stop_pattern: str,
) -> tuple[Optional[int], Optional[int]]:
    """Locate the [heading, next-section-heading) index range for a section.

    Prefers heading-like elements so that a passing cross-reference in prose
    ("see Item 1A of this Form 10-K") is not mistaken for the section itself.
    """
    start_re = re.compile(start_pattern, re.IGNORECASE)
    stop_re = re.compile(stop_pattern, re.IGNORECASE)

    candidates = [i for i, e in enumerate(elements) if start_re.search(e.text)]
    headings = [i for i in candidates if _is_heading(elements[i])]
    for start in headings or candidates:
        for j in range(start + 1, len(elements)):
            if stop_re.search(elements[j].text) and _is_heading(elements[j]):
                return start, j
        return start, len(elements)

    return None, None


def _is_heading(element) -> bool:
    """A short, title-typed element — i.e. a section heading rather than prose."""
    return "Title" in type(element).__name__ and len(element.text) <= 200


def _table_to_markdown(element) -> str:
    """Markdown for a sec-parser TableElement, falling back to BS4 conversion."""
    try:
        return element.table_to_markdown()
    except Exception as exc:  # malformed/nested tables — not worth failing over
        logger.debug("table_to_markdown failed, using BS4 fallback: %s", exc)

    try:
        soup = BeautifulSoup(element.html_tag.get_source_code(), "lxml")
        table = soup.find("table")
        return _html_table_to_markdown(table) if table else ""
    except Exception as exc:
        logger.debug("BS4 table fallback failed: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# Strategy 2: Regex + BeautifulSoup fallback
# ---------------------------------------------------------------------------

def _parse_with_regex(html: str) -> list[ParsedSection]:
    """Extract sections using regex heading detection on raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    full_text = soup.get_text(separator="\n")

    sections: list[ParsedSection] = []
    for section_key, meta in TARGET_SECTIONS.items():
        text = _extract_section_regex(full_text, meta["patterns"], meta["stop_patterns"])
        if text and len(text.strip()) > MIN_SECTION_CHARS:
            sections.append(
                ParsedSection(
                    section_key=section_key,
                    section_display=meta["display"],
                    raw_text=text,
                    element_type="narrative",
                )
            )

    # Also extract tables
    for section in sections:
        if section.section_key in ("item_7", "item_8"):
            tables = _extract_tables_as_markdown(soup)
            if tables:
                sections.append(
                    ParsedSection(
                        section_key=section.section_key + "_tables",
                        section_display=section.section_display + " (Tables)",
                        raw_text="\n\n".join(tables),
                        element_type="table",
                    )
                )
            break

    return sections


def _extract_section_regex(text: str, start_patterns: list[str], stop_patterns: list[str]) -> Optional[str]:
    """Extract text between start and stop heading patterns.

    Every heading pattern also matches its table-of-contents entry, where the
    stop pattern follows one line later. Rather than trusting the first hit, try
    each candidate in document order and take the first that yields a section of
    plausible length, falling back to the longest candidate.
    """
    start_re = re.compile(
        "|".join(start_patterns),
        re.IGNORECASE | re.MULTILINE,
    )
    stop_re = re.compile(
        "|".join(stop_patterns),
        re.IGNORECASE | re.MULTILINE,
    )

    best = ""
    for start_match in start_re.finditer(text):
        remaining = text[start_match.start():]
        stop_match = stop_re.search(remaining[len(start_match.group()):])
        if stop_match:
            end = len(start_match.group()) + stop_match.start()
            candidate = remaining[:end]
        else:
            candidate = remaining[:50000]  # cap section at 50k chars

        if len(candidate.strip()) > MIN_SECTION_CHARS:
            return candidate
        if len(candidate) > len(best):
            best = candidate

    return best or None


def _extract_tables_as_markdown(soup: BeautifulSoup) -> list[str]:
    """Convert HTML tables to Markdown format."""
    tables: list[str] = []
    for table in soup.find_all("table"):
        md = _html_table_to_markdown(table)
        if md and len(md) > 50:
            tables.append(md)
    return tables[:20]  # cap number of tables


def _html_table_to_markdown(table: Tag) -> str:
    """Convert a single HTML table element to Markdown."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [_clean_text(td.get_text()) for td in tr.find_all(["td", "th"])]
        if any(c.strip() for c in cells):
            rows.append(cells)

    if not rows:
        return ""

    # Normalize column count
    max_cols = max(len(r) for r in rows)
    for row in rows:
        while len(row) < max_cols:
            row.append("")

    lines: list[str] = []
    header = rows[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * max_cols) + "|")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
