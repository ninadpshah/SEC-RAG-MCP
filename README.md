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
