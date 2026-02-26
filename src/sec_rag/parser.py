"""10-K filing HTML parser.

Extraction strategy (in order of preference):
  1. sec-parser library (preferred — handles modern SEC HTML)
  2. Regex-based heading detection (fallback for older filings)
  3. BeautifulSoup heading detection (last resort)
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from bs4 import BeautifulSoup, Tag

from .models import ParsedSection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Section target configuration
# ---------------------------------------------------------------------------

TARGET_SECTIONS: dict[str, dict] = {
    "item_1": {
        "display": "Item 1 - Business",
        "patterns": [
            r"item\s*1[.\s]*(?:business|description of business)",
        ],
        "stop_patterns": [r"item\s*1a", r"item\s*2"],
    },
    "item_1a": {
        "display": "Item 1A - Risk Factors",
        "patterns": [r"item\s*1a[.\s]*risk factors"],
        "stop_patterns": [r"item\s*1b", r"item\s*2"],
    },
    "item_3": {
        "display": "Item 3 - Legal Proceedings",
        "patterns": [r"item\s*3[.\s]*legal proceedings"],
        "stop_patterns": [r"item\s*4"],
    },
    "item_7": {
        "display": "Item 7 - Management's Discussion and Analysis",
        "patterns": [
            r"item\s*7[.\s]*management['\u2019]?s discussion",
            r"item\s*7[.\s]*management discussion",
        ],
        "stop_patterns": [r"item\s*7a", r"item\s*8"],
    },
    "item_8": {
        "display": "Item 8 - Financial Statements",
        "patterns": [r"item\s*8[.\s]*financial statements"],
        "stop_patterns": [r"item\s*9"],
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
    """Use the sec-parser library to extract structured sections."""
    import sec_parser as sp

    tree = sp.TreeBuilder().build(html)
    sections: list[ParsedSection] = []

    for section_key, meta in TARGET_SECTIONS.items():
        texts: list[str] = []
        for node in tree.nodes:
            node_text = str(node).lower()
            for pat in meta["patterns"]:
                if re.search(pat, node_text, re.IGNORECASE):
                    texts.append(_clean_text(str(node)))
                    break

        if texts:
            combined = "\n\n".join(texts)
            sections.append(
                ParsedSection(
                    section_key=section_key,
                    section_display=meta["display"],
                    raw_text=combined,
                    element_type="narrative",
                )
            )

    return sections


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
        if text and len(text.strip()) > 200:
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
    """Extract text between start and stop heading patterns."""
    start_re = re.compile(
        "|".join(start_patterns),
        re.IGNORECASE | re.MULTILINE,
    )
    stop_re = re.compile(
        "|".join(stop_patterns),
        re.IGNORECASE | re.MULTILINE,
    )

    start_match = start_re.search(text)
    if not start_match:
        return None

    remaining = text[start_match.start():]
    stop_match = stop_re.search(remaining[len(start_match.group()):])
    if stop_match:
        end = len(start_match.group()) + stop_match.start()
        return remaining[:end]

    return remaining[:50000]  # cap section at 50k chars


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
