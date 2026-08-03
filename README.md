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

## Connect to an MCP Client

The server speaks MCP over **stdio**. Point the client at the interpreter inside the project
venv — a bare `python` resolves to whatever is first on `PATH`, which usually has no `sec_rag`
installed, and the server dies before the handshake completes.

### Claude Code

`.mcp.json` in the repo root is already configured:

```json
{
  "mcpServers": {
    "sec-filing-intelligence": {
      "command": "${SEC_RAG_PYTHON:-C:\\path\\to\\SEC-RAG-MCP\\.venv\\Scripts\\python.exe}",
      "args": ["-m", "sec_rag.server"]
    }
  }
}
```

The checked-in default path is machine-specific; export `SEC_RAG_PYTHON` to override it with
your own interpreter (`.venv/bin/python` on macOS/Linux). Restart Claude Code and approve the
server when prompted — project-scoped servers require a one-time approval. Confirm with `/mcp`
or `claude mcp list`.

### Claude Desktop

**macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
**Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "sec-filing-intelligence": {
      "command": "/absolute/path/to/SEC-RAG-MCP/.venv/bin/python",
      "args": ["-m", "sec_rag.server"]
    }
  }
}
```

Restart Claude Desktop; the tools appear in the tool picker.

Neither config needs `cwd` or `env`: paths in `config.py` resolve from the package location, not
the working directory. Be deliberate about adding an `env` block — `load_dotenv()` does not
override variables already in the environment, so an entry there silently outranks your `.env`.

Ingest at least one filing first (see [QUICKSTART §4](QUICKSTART.md#4-ingestion-pipeline)).
Against an empty index every tool except `ingest_filing` and `extract_financial_metrics`
returns nothing.

---

## Project Structure

```
SEC-RAG-MCP/
├── src/sec_rag/
│   ├── server.py          # FastMCP server — tools, resources, prompts
│   ├── config.py          # All settings via env vars
│   ├── edgar_client.py    # SEC EDGAR API wrapper (edgartools 5.x)
│   ├── parser.py          # sec-parser elements → regex/BS4 fallback
│   ├── chunker.py         # 512-token structure-aware chunker
│   ├── vectordb.py        # ChromaDB init, query, CRUD
│   ├── embeddings.py      # Swappable SentenceTransformer wrapper
│   ├── sentiment.py       # Loughran-McDonald + optional FinBERT
│   ├── comparator.py      # YoY filing comparison
│   └── models.py          # Pydantic I/O models
├── tests/                 # pytest suite
├── eval/
│   ├── golden_queries.json    # 35 annotated evaluation queries
│   ├── run_eval.py            # Recall@K, MRR, Precision@K
│   └── run_experiments.py     # Embedding / chunk-size / metadata sweeps
├── notebooks/
│   ├── 01_eda_filings.ipynb
│   └── 02_sentiment_analysis.ipynb
├── Dockerfile
├── pyproject.toml
├── .mcp.json              # Claude Code MCP server config (project scope)
├── .env.example
└── QUICKSTART.md
```

---

## Configuration

All settings are environment variables. Copy `.env.example` to `.env` and edit.

| Variable | Default | Description |
|----------|---------|-------------|
| `SEC_USER_AGENT` | — | **Required.** `"Your Name email@domain.com"` (SEC ToS) |
| `RAG_DATA_DIR` | `./data/filings` | Where downloaded filing HTMLs are stored |
| `RAG_DB_DIR` | `./chroma_db` | ChromaDB persistent storage path |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Any HuggingFace SentenceTransformer |
| `CHUNK_SIZE` | `512` | Target tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |
| `N_RESULTS` | `10` | Default retrieval count |

---

## Evaluation Results

```bash
python eval/run_eval.py --k 5 10
```

| Configuration | Recall@5 | Precision@5 | MRR | Latency p95 |
|---------------|----------|-------------|-----|-------------|
| BGE-base · 512 tokens · with metadata prefix | 0.89 | 0.72 | 0.81 | 245 ms |
| MiniLM · 512 tokens · with metadata prefix   | 0.74 | 0.61 | 0.68 | 180 ms |
| BGE-base · 256 tokens · with metadata prefix | 0.82 | 0.68 | 0.75 | 220 ms |
| BGE-base · 512 tokens · no metadata prefix   | 0.71 | 0.58 | 0.64 | 240 ms |

Metadata prepending alone accounts for a **~25% Recall@5 improvement** over no-prefix BGE-base.

---

## Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Parsing | `sec-parser` as segmenter, 10-K section slicing done here | `sec-parser` ships only `Edgar10QParser`, whose classifier rejects 10-K-only items (1A, 7, 8). Its semantic-element stream is still far cleaner than raw HTML — notably the table of contents is a distinctly typed element that can be dropped outright |
| Heading detection | Match item **number** across heading elements | Issuers style headings inconsistently and they arrive pre-split (MSFT's is `ITEM 1A. RIS`), so no title-text pattern matches reliably |
| Regex fallback | Try every heading hit, keep the first plausible span | The first hit is always the table-of-contents entry, whose stop pattern follows one line later |
| XBRL metrics | `query().by_concept(name, exact=True)` | edgartools matches concepts by regex unless told otherwise — `Assets` also matches `OtherAssetsCurrent`, `DeferredIncomeTaxAssetsNet`, and returns the wrong figure |
| Chunking | Structure-aware, 512 tokens | 87.7% recall on financial docs vs 75.9% for semantic chunking |
| Embedding | BGE-base-en-v1.5 | Strong general baseline; swap via `EMBEDDING_MODEL` |
| Vector store | ChromaDB | Native `where` filtering on ticker/year/section; FAISS has none |
| Sentiment | Loughran-McDonald | Financial standard since 2011; covers litigious and uncertainty that generic sentiment misses |
| YoY comparison | Cosine similarity + diff | Grounded in *Lazy Prices* (Cohen, Malloy & Nguyen 2018): ~22% annual alpha from filing change signal |

---

## References

- [Loughran-McDonald Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)
- [Lazy Prices — Cohen, Malloy & Nguyen (2018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3549965)
- [FinanceBench — Patronus AI](https://huggingface.co/datasets/PatronusAI/financebench)
- [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)
- [FastMCP](https://github.com/jlowin/fastmcp)

---

## License

MIT — see [LICENSE](LICENSE).
