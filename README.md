# SEC Filing Intelligence

An MCP server with a RAG pipeline over SEC EDGAR 10-K filings.

[![Python](https://img.shields.io/badge/python-3.11+-blue)](https://python.org)
[![FastMCP](https://img.shields.io/badge/FastMCP-0.9%2B-green)](https://github.com/jlowin/fastmcp)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6%2B-purple)](https://trychroma.com)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](#license)

> Financial analysts spend 40+ hours per quarter manually reading SEC 10-K filings to track risk
> language changes and compare disclosures. This system automates that — download, parse, embed,
> and query any 10-K from SEC EDGAR through a standard MCP interface usable from Claude Code,
> Claude Desktop, Cursor, or any MCP-compatible client.

**[→ Step-by-step run instructions: QUICKSTART.md](QUICKSTART.md)**

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                      MCP Client                             │
│        (Claude Code / Claude Desktop / Cursor / Custom)      │
└───────────────────────┬────────────────────────────────────┘
                        │  MCP Protocol (stdio)
┌───────────────────────▼────────────────────────────────────┐
│                FastMCP Server  (server.py)                   │
│                                                              │
│  Tools                          Resources                    │
│  ├─ search_filings              ├─ sec://status              │
│  ├─ search_by_section           ├─ sec://companies           │
│  ├─ compare_filings_yoy         └─ sec://filings/{ticker}   │
│  ├─ get_risk_sentiment                                       │
│  ├─ extract_financial_metrics   Prompts                      │
│  ├─ ingest_filing               ├─ filing_analysis           │
│  └─ list_filings                ├─ risk_comparison           │
│                                 └─ earnings_deep_dive        │
└──────────┬───────────────┬──────────────────┬───────────────┘
           │               │                  │
┌──────────▼──────────┐ ┌──▼─────────────┐ ┌─▼──────────────────┐
│   RAG Pipeline       │ │  EDGAR Client  │ │  Analytics Engine   │
│                      │ │                │ │                     │
│  ChromaDB            │ │  edgartools    │ │  Loughran-McDonald  │
│  BGE-base-en-v1.5    │ │  sec-parser    │ │  YoY Comparison     │
│  Metadata filtering  │ │  XBRL extract  │ │  Cosine similarity  │
│  512-token chunks    │ │  Rate limiter  │ │  Topic detection    │
└──────────────────────┘ └────────────────┘ └─────────────────────┘
```

---

## What It Does

| Capability | Description |
|-----------|-------------|
| **Ingest** | Download any 10-K from SEC EDGAR, extract Items 1/1A/3/7/8 plus their tables, chunk with structure awareness, embed and store |
| **Search** | Semantic search with metadata filtering by ticker, year, and section |
| **Sentiment** | Loughran-McDonald scoring across 5 financial categories (negative, positive, litigious, uncertainty, constraining) |
| **Compare** | Year-over-year cosine similarity + sentiment delta + new/removed topic detection (based on the "Lazy Prices" paper) |
| **Metrics** | XBRL-extracted financials: revenue, net income, EPS, total assets, operating cash flow |
| **Evaluate** | Recall@K, MRR, Precision@K against 35 golden queries; parameter sweep experiments |

---

## Tools Reference

| Tool | Parameters | What It Returns |
|------|-----------|-----------------|
| `search_filings` | `query`, `n_results`, `ticker_filter`, `year_filter`, `section_filter` | Ranked chunks with score + source metadata |
| `search_by_section` | `query`, `section`, `ticker`, `n_results` | Chunks filtered to one 10-K item |
| `compare_filings_yoy` | `ticker`, `section`, `year1`, `year2` | Cosine similarity, sentiment delta, added/removed topics |
| `get_risk_sentiment` | `ticker`, `fiscal_year`, `return_breakdown` | LM scores per filing; optional per-chunk breakdown |
| `extract_financial_metrics` | `ticker`, `fiscal_year` | XBRL-sourced financials dict |
| `ingest_filing` | `ticker`, `year`, `filing_type` | Ingestion summary (sections, chunk count) |
| `list_filings` | `ticker_filter` | All indexed filings with metadata |

### Section aliases accepted by all tools

```
risk_factors, risks  →  item_1a       business    →  item_1
mda, management      →  item_7        legal       →  item_3
financials           →  item_8
```

Tables extracted from Items 7 and 8 are stored under `item_7_tables` / `item_8_tables`
(`element_type: "table"`) and are addressable by those raw keys.

---

## Quick Install

```bash
git clone https://github.com/ninadpshah/SEC-RAG-MCP
cd SEC-RAG-MCP
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # then set SEC_USER_AGENT
```

See **[QUICKSTART.md](QUICKSTART.md)** for the full pipeline walkthrough.

---
