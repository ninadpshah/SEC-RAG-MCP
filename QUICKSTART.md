# Quickstart — SEC Filing Intelligence

End-to-end walkthrough for every pipeline in this project.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [Environment Setup](#3-environment-setup)
4. [Ingestion Pipeline](#4-ingestion-pipeline)
5. [Verify the Index](#5-verify-the-index)
6. [Search Pipeline (Python)](#6-search-pipeline-python)
7. [Sentiment Analysis Pipeline](#7-sentiment-analysis-pipeline)
8. [Year-over-Year Comparison Pipeline](#8-year-over-year-comparison-pipeline)
9. [Financial Metrics Extraction](#9-financial-metrics-extraction)
10. [Run the MCP Server](#10-run-the-mcp-server)
11. [Connect an MCP Client](#11-connect-an-mcp-client)
12. [Evaluation Harness](#12-evaluation-harness)
13. [Experiment Sweeps](#13-experiment-sweeps)
14. [Tests](#14-tests)
15. [Jupyter Notebooks](#15-jupyter-notebooks)
16. [Docker](#16-docker)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.11+ | `python --version` |
| pip | 23+ | `pip --version` |
| Git | any | for cloning |
| Internet access | — | SEC EDGAR downloads + model downloads |
| Disk space | ~5 GB | embedding model cache + filings |

---

## 2. Installation

```bash
# Clone the repo
git clone https://github.com/ninadpshah/SEC-RAG-MCP
cd SEC-RAG-MCP

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

# Install with dev dependencies (pytest, ruff, jupyter)
pip install -e ".[dev]"
```

Verify the install:

```bash
python -c "import sec_rag; print('OK')"
```

---

## 3. Environment Setup

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

```dotenv
# SEC requires a valid name + email in every request (10 req/sec limit)
SEC_USER_AGENT="Jane Smith jane@example.com"
```

All other variables have working defaults. See `README.md` for the full table.

---

## 4. Ingestion Pipeline

The ingestion pipeline is: **download HTML from EDGAR → parse sections → chunk → embed → store in ChromaDB**.

### 4a. Ingest a single filing (most recent 10-K)

```python
# scripts/ingest_one.py  — or run interactively
import sys; sys.path.insert(0, "src")
from sec_rag import config; config.ensure_dirs()
from sec_rag.server import ingest_filing

result = ingest_filing(ticker="AAPL")
print(result)
# {
#   "ticker": "AAPL",
#   "company_name": "Apple Inc.",
#   "fiscal_year": 2024,
#   "filing_date": "2024-11-01",
#   "sections_ingested": ["item_1", "item_1a", "item_3", "item_7",
#                         "item_7_tables", "item_8", "item_8_tables"],
#   "total_chunks": 104,
#   "status": "success"
# }
```

Tables inside Items 7 and 8 are stored as separate `*_tables` sections with
`element_type: "table"`, so a chunk never mixes narrative prose with a financial table.

A section is skipped when it holds under 200 characters. That is usually correct rather than a
failure — Microsoft's Item 3, for instance, is a one-line cross-reference to a note in Item 8,
so `MSFT` legitimately has no `item_3`.

### 4b. Ingest a specific year

```python
result = ingest_filing(ticker="TSLA", year=2022)
result = ingest_filing(ticker="TSLA", year=2023)
result = ingest_filing(ticker="TSLA", year=2024)
```

### 4c. Batch ingest — 5 companies × 3 years (15 filings)

```python
from sec_rag.server import ingest_filing

tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
years   = [2022, 2023, 2024]

for ticker in tickers:
    for year in years:
        result = ingest_filing(ticker=ticker, year=year)
        status = result.get("status", "error")
        chunks = result.get("total_chunks", 0)
        print(f"  {ticker} {year}: {status} — {chunks} chunks")
```

Run it:

```bash
python -c "
import sys; sys.path.insert(0, 'src')
from sec_rag import config; config.ensure_dirs()
from sec_rag.server import ingest_filing

tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA']
years   = [2022, 2023, 2024]
for t in tickers:
    for y in years:
        r = ingest_filing(ticker=t, year=y)
        print(t, y, r.get('status'), r.get('total_chunks', 0), 'chunks')
"
```

> **Note:** SEC EDGAR limits requests to 10/sec. `edgartools` handles this automatically, but a
> full 15-filing batch takes ~5–10 minutes depending on filing size.

### 4d. What gets stored

Each filing is split into chunks with this metadata structure:

```python
{
    "ticker": "AAPL",
    "company_name": "Apple Inc.",
    "fiscal_year": 2024,
    "filing_date": "2024-11-01",
    "section": "item_1a",
    "section_display": "Item 1A - Risk Factors",
    "element_type": "narrative",       # or "table"
    "has_financial_figures": True,
    "mentions_litigation": False,
    "mentions_regulation": True,
    "key_topics": "China, Supply, Manufacturing, Regulatory, iPhone",
}
```

The chunk text is embedded as:

```
[Ticker: AAPL] [Year: 2024] [Section: Item 1A - Risk Factors] [Filing: 10-K]
The Company is subject to complex and changing laws and regulations...
```

---

## 5. Verify the Index

After ingesting, confirm data is in ChromaDB:

```python
import sys; sys.path.insert(0, "src")
from sec_rag.vectordb import VectorDB

db = VectorDB()
print("Total chunks:", db.count())
print("Tickers:     ", db.list_tickers())
print()
for f in db.list_filings():
    print(f"  {f['ticker']:5} {f['fiscal_year']}  {f['chunk_count']:4} chunks  sections: {f['sections']}")
```

Actual output after `python ingest_demo.py` (the 4-filing demo set):

```
Total chunks:  609
Tickers:       ['AAPL', 'MSFT', 'TSLA']

  AAPL  2023   107 chunks  sections: ['item_1', 'item_1a', 'item_3', 'item_7', 'item_7_tables', 'item_8', 'item_8_tables']
  AAPL  2024   104 chunks  sections: ['item_1', 'item_1a', 'item_3', 'item_7', 'item_7_tables', 'item_8', 'item_8_tables']
  MSFT  2024   187 chunks  sections: ['item_1', 'item_1a', 'item_7', 'item_7_tables', 'item_8', 'item_8_tables']
  TSLA  2024   211 chunks  sections: ['item_1', 'item_1a', 'item_3', 'item_7', 'item_7_tables', 'item_8', 'item_8_tables']
```

Chunk counts vary widely with filing length; 100–210 per 10-K is typical. **A count of 0 means
parsing failed, not that the download failed** — see [Troubleshooting](#17-troubleshooting).

---

## 6. Search Pipeline (Python)

You can call all tools directly from Python without running the MCP server.

### Basic semantic search

```python
from sec_rag.server import search_filings

results = search_filings(
    query="supply chain manufacturing risks in Asia",
    n_results=5,
)
for r in results:
    print(f"[{r['score']:.3f}] {r['ticker']} {r['fiscal_year']} · {r['section_display']}")
    print(f"  {r['text'][:120]}...")
    print()
```

### Filter by ticker and year

```python
results = search_filings(
    query="revenue growth drivers",
    ticker_filter="MSFT",
    year_filter=2024,
    n_results=5,
)
```

### Filter by section

```python
results = search_filings(
    query="AI regulation risks",
    section_filter="risk_factors",   # or "item_1a"
    n_results=10,
)
```

### Search within a specific section

```python
from sec_rag.server import search_by_section

results = search_by_section(
    query="autonomous vehicle regulatory approval",
    section="risk_factors",
    ticker="TSLA",
    n_results=5,
)
```

### Cross-company search (no ticker filter)

```python
results = search_filings(
    query="which companies mention OpenAI or large language models",
    section_filter="risk_factors",
    n_results=10,
)
tickers_found = {r["ticker"] for r in results}
print("Companies mentioning AI/LLM risks:", tickers_found)
```

---

## 7. Sentiment Analysis Pipeline

### Score a single company's risk factors

```python
from sec_rag.server import get_risk_sentiment

scores = get_risk_sentiment(ticker="AAPL", fiscal_year=2024)
print(scores)
# {
#   "ticker": "AAPL",
#   "fiscal_year": 2024,
#   "section": "risk_factors",
#   "lm_scores": {
#     "negative":     0.082,
#     "positive":     0.023,
#     "litigious":    0.031,
#     "uncertainty":  0.045,
#     "constraining": 0.019
#   },
#   "net_sentiment": -0.059,
#   "total_words": 12450
# }
```

### Get per-chunk breakdown

```python
scores = get_risk_sentiment(ticker="AAPL", fiscal_year=2024, return_breakdown=True)
for chunk in scores["chunk_breakdown"][:3]:
    print(f"  net={chunk['net_sentiment']:+.4f}  words={chunk['total_words']}")
```

### Compare sentiment across years for one company

```python
from sec_rag.sentiment import SentimentAnalyzer
from sec_rag.vectordb import VectorDB

db = VectorDB()
sa = SentimentAnalyzer()

for year in [2022, 2023, 2024]:
    chunks = db.get_chunks_for_section("TSLA", year, "risk_factors")
    if not chunks:
        continue
    scores = sa.score_chunks(chunks, "TSLA", year, "risk_factors")
    agg = sa.aggregate_scores(scores)
    print(f"TSLA {year}  net={agg.net_sentiment:+.4f}  neg={agg.lm_scores['negative']:.4f}  unc={agg.lm_scores['uncertainty']:.4f}")
```

### Compare sentiment across all companies for one year

```python
from sec_rag.vectordb import VectorDB
from sec_rag.sentiment import SentimentAnalyzer

db = VectorDB()
sa = SentimentAnalyzer()

for ticker in db.list_tickers():
    chunks = db.get_chunks_for_section(ticker, 2024, "risk_factors")
    if not chunks:
        continue
    agg = sa.aggregate_scores(sa.score_chunks(chunks, ticker, 2024, "risk_factors"))
    print(f"{ticker:5}  net={agg.net_sentiment:+.4f}  litigious={agg.lm_scores['litigious']:.4f}")
```

---

## 8. Year-over-Year Comparison Pipeline

Based on the *Lazy Prices* paper: significant language changes in annual filings predict negative subsequent returns.

### Compare a single company across two years

```python
from sec_rag.server import compare_filings_yoy

result = compare_filings_yoy(
    ticker="TSLA",
    section="risk_factors",
    year1=2022,
    year2=2024,
)
print(result)
# {
#   "ticker": "TSLA",
#   "section": "risk_factors",
#   "year1": 2022,
#   "year2": 2024,
#   "cosine_similarity": 0.847,      # 1.0 = identical
#   "change_magnitude": "moderate",   # low / moderate / high / very_high
#   "sentiment_delta": {
#     "negative":    +0.015,
#     "litigious":   +0.008,
#     "uncertainty": -0.003
#   },
#   "new_risk_topics":     ["AI regulation", "Autonomous liability"],
#   "removed_risk_topics": ["COVID-19 supply chain"],
#   "chunks_added": 4,
#   "chunks_removed": 2
# }
```

### Change magnitude thresholds

| `cosine_similarity` | `change_magnitude` | Signal |
|--------------------|--------------------|--------|
| ≥ 0.95 | `low` | Nearly identical filing — no signal |
| 0.85 – 0.94 | `moderate` | Some language updates |
| 0.70 – 0.84 | `high` | Material language changes |
| < 0.70 | `very_high` | Major restructuring of disclosures |

### Scan all companies for the biggest year-over-year changes

```python
from sec_rag.vectordb import VectorDB
from sec_rag.comparator import FilingComparator
from sec_rag.sentiment import SentimentAnalyzer

db = VectorDB()
comp = FilingComparator(db, SentimentAnalyzer())

results = []
for ticker in db.list_tickers():
    result = comp.compare(ticker, "risk_factors", 2022, 2024)
    results.append((ticker, result.cosine_similarity, result.change_magnitude))

# Sort by most changed
for ticker, sim, mag in sorted(results, key=lambda x: x[1]):
    print(f"{ticker:5}  similarity={sim:.3f}  magnitude={mag}")
```

### Compare the MD&A section

```python
result = compare_filings_yoy(ticker="MSFT", section="mda", year1=2023, year2=2024)
print(f"MD&A similarity: {result['cosine_similarity']:.3f}")
print(f"New topics: {result['new_risk_topics']}")
```

---

## 9. Financial Metrics Extraction

Pulls structured XBRL data directly from SEC filings (no text retrieval).

```python
from sec_rag.server import extract_financial_metrics

metrics = extract_financial_metrics(ticker="AAPL", fiscal_year=2024)
print(metrics)
# {
#   "ticker": "AAPL",
#   "fiscal_year": 2024,
#   "revenue": 391035000000.0,
#   "net_income": 93736000000.0,
#   "eps_diluted": 6.08,
#   "total_assets": 364980000000.0,
#   "operating_cash_flow": 118254000000.0,
#   "raw": {"entity_name": "Apple Inc.", "document_type": "10-K",
#           "period_of_report": "2024-09-28"},
# }
```

`raw` carries provenance only — which XBRL document the figures came from. `period_of_report`
is the useful field: values are pinned to it, and it is not always the fiscal year you asked
for. Tesla's 10-K filed in January 2024 reports on `2023-12-31`, and this project keys filings
by *filing* year, so `fiscal_year: 2024` there describes FY2023 results.

Compare revenue across companies:

```python
for ticker in ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]:
    m = extract_financial_metrics(ticker=ticker, fiscal_year=2024)
    rev = m.get("revenue")
    ni  = m.get("net_income")
    if rev:
        print(f"{ticker:5}  revenue=${rev/1e9:8.1f}B  net_income=${ni/1e9:7.1f}B" if ni else f"{ticker:5}  revenue=${rev/1e9:8.1f}B")
```

---

## 10. Run the MCP Server

The server exposes all tools over the MCP protocol (stdio).

```bash
python -m sec_rag.server           # with the venv active
# .venv/bin/python -m sec_rag.server        # macOS/Linux, without activating
# .venv\Scripts\python.exe -m sec_rag.server   # Windows, without activating
```

The server starts and waits for an MCP client to connect over stdio. It logs startup info to stderr:

```
2024-11-01 12:00:00 [INFO] VectorDB initialized: collection=sec_filings ...
2024-11-01 12:00:01 [INFO] SEC Filing Intelligence server started. Collection has 609 chunks.
```

Running it by hand is also the fastest way to read a startup traceback — a client will only
report the connection as failed.

To test the server is working before connecting a client, use FastMCP's built-in inspector:

```bash
fastmcp dev src/sec_rag/server.py
```

This opens an interactive browser-based tool inspector at `http://localhost:5173`.

---

## 11. Connect an MCP Client

> **Use the venv interpreter, not a bare `python`.** `python` resolves to whatever is first on
> `PATH`, which usually has no `sec_rag` installed. The server then exits during import and the
> client reports only "connection closed".

Ingest at least one filing first (§4). Against an empty index every tool except `ingest_filing`
and `extract_financial_metrics` returns nothing.

### 11a. Claude Code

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

Claude Code expands `${VAR:-default}`, so the committed absolute path is only a fallback —
export `SEC_RAG_PYTHON` to point at your own interpreter:

```bash
export SEC_RAG_PYTHON="$PWD/.venv/bin/python"        # macOS/Linux
```

Restart Claude Code and approve the server when prompted (project-scoped servers require a
one-time approval). Verify:

```bash
claude mcp list          # or /mcp inside a session
# sec-filing-intelligence: ... - ✓ Connected
```

### 11b. Claude Desktop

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

Restart Claude Desktop. The tools will appear in the tool picker.

### 11c. On `cwd` and `env`

Neither is required. `config.py` derives `RAG_DATA_DIR` and `RAG_DB_DIR` from the package
location rather than the working directory, so the server finds the same `chroma_db/` no matter
where the client launches it.

Add `env` entries only when you want them to win: `load_dotenv()` does **not** override
variables already present in the environment, so an `env` block in the client config silently
takes precedence over `.env`.

**Example prompts to try in Claude:**

```
Ingest Apple's most recent 10-K filing.

What are the top supply chain risks Apple disclosed in 2024?

Compare Tesla's risk factors between 2022 and 2024. What new topics appeared?

What is the sentiment score for Microsoft's risk factors in 2024?

Search all companies for mentions of AI regulation risks.

Analyze Apple's MD&A for fiscal year 2024 and identify the key revenue drivers.
```

---

## 12. Evaluation Harness

Measures retrieval quality against 35 annotated golden queries.
Run this **after** ingesting at least the 5 default companies for 2022–2024.

### Run evaluation

```bash
python eval/run_eval.py
```

This computes Recall@5, Recall@10, Precision@5, Precision@10, MRR, Section Accuracy, and latency.

### Specify K values

```bash
python eval/run_eval.py --k 5 10 20
```

### Save results to a custom path

```bash
python eval/run_eval.py --output eval/results/my_run.csv
```

### Sample output

```
=== EVALUATION RESULTS ===
Recall@5:     0.8912
Recall@10:    0.9341
Precision@5:  0.7240
Precision@10: 0.6182
MRR:          0.8103
Section Acc:  0.8760
Ticker Acc:   0.9120
Latency p50:  198 ms
Latency p95:  312 ms

Per-query results saved to eval/results/eval_results.csv
```

### What the metrics mean

| Metric | Definition |
|--------|-----------|
| **Recall@K** | Fraction of expected keywords found anywhere in the top-K results |
| **Precision@K** | Fraction of top-K results that contain at least one expected keyword |
| **MRR** | Reciprocal rank of the first relevant result (1.0 = first result is relevant) |
| **Section Accuracy** | Fraction of results whose section matches the expected section |
| **Ticker Accuracy** | Fraction of results from the expected ticker(s) |
| **Latency p50/p95** | Query latency distribution in milliseconds |

---

## 13. Experiment Sweeps

Runs a grid of configurations and compares retrieval quality. Results saved to `eval/results/experiments.csv`.

### Run all four experiments

```bash
python eval/run_experiments.py
```

### Run specific experiments only

```bash
# Just embedding model comparison
python eval/run_experiments.py --experiments embedding

# Chunk size and metadata prepend
python eval/run_experiments.py --experiments chunk_size metadata_prepend
```

### Available experiments

| Experiment | Variable | Values Tested |
|-----------|----------|---------------|
| `embedding` | `EMBEDDING_MODEL` | `bge-base-en-v1.5`, `all-MiniLM-L6-v2`, `bge-small-en-v1.5` |
| `chunk_size` | `CHUNK_SIZE` | 256, 512, 1024 |
| `metadata_prepend` | prefix on/off | `True`, `False` |
| `section_filter` | filter strategy | `chromadb_where`, `post_filter` |

### Sample output

```
============================================================
EXPERIMENT SUMMARY
============================================================
Experiment   Variable                  Value              R@5    P@5    MRR    Lat
------------------------------------------------------------
embedding    embedding_model           BAAI/bge-base...  0.8900 0.7200 0.8100  198ms
embedding    embedding_model           all-MiniLM-L6...  0.7380 0.6050 0.6810  155ms
embedding    embedding_model           BAAI/bge-small... 0.8120 0.6740 0.7520  162ms
chunk_size   chunk_size                256               0.8190 0.6810 0.7490  185ms
chunk_size   chunk_size                512               0.8890 0.7200 0.8080  198ms
chunk_size   chunk_size                1024              0.8640 0.7010 0.7890  226ms
...
```

---

## 14. Tests

```bash
# Run all tests
pytest tests/ -v

# Run a single module
pytest tests/test_chunker.py -v
pytest tests/test_sentiment.py -v
pytest tests/test_vectordb.py -v
pytest tests/test_parser.py -v
pytest tests/test_server.py -v

# Run with coverage report
pytest tests/ --cov=sec_rag --cov-report=term-missing

# Run only fast tests (skip vectordb integration tests)
pytest tests/ -v -k "not vectordb"
```

> Tests for `vectordb` and `server` spin up a real ChromaDB instance in a `tmp_path` fixture
> and download the `all-MiniLM-L6-v2` embedding model (~90 MB) on first run.

---

## 15. Jupyter Notebooks

```bash
# Install Jupyter if not already installed
pip install jupyter

# Start the notebook server
jupyter notebook notebooks/
```

| Notebook | What It Shows |
|----------|--------------|
| `01_eda_filings.ipynb` | Chunk count by company/year, section distribution, word count histogram, metadata attribute rates, sample search |
| `02_sentiment_analysis.ipynb` | Sentiment trends over time, risk factor similarity heatmap, new/removed risk topics, most common themes, Lazy Prices correlation chart |

Both notebooks use Plotly for interactive charts. Run all cells top-to-bottom after ingesting filings.

---

## 16. Docker

```bash
# Build the image
docker build -t sec-filing-intelligence .

# Run — mount local chroma_db and data dirs so state persists
docker run \
  -e SEC_USER_AGENT="Your Name your-email@domain.com" \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/data:/app/data \
  -p 8000:8000 \
  sec-filing-intelligence
```

To pre-populate the index inside the container before running the server:

```bash
docker run --rm \
  -e SEC_USER_AGENT="Your Name your-email@domain.com" \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/data:/app/data \
  sec-filing-intelligence \
  python -c "
from sec_rag import config; config.ensure_dirs()
from sec_rag.server import ingest_filing
for t in ['AAPL','MSFT','GOOG','AMZN','TSLA']:
    print(ingest_filing(ticker=t))
"
```

---

## 17. Troubleshooting

### `edgar.exceptions.NoFilingsFound` or `NoneType` on filing fetch

SEC EDGAR uses a User-Agent header to enforce its ToS. If `SEC_USER_AGENT` is not set or is a generic value, requests may be blocked.

```bash
# Check your .env
grep SEC_USER_AGENT .env
# Must be:  "Firstname Lastname email@domain.com"
```

### `sentence_transformers` model download fails

Models are downloaded from HuggingFace on first use. If you're behind a proxy or have no internet:

```bash
# Pre-download to local cache
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"
```

### ChromaDB `InvalidDimensionException` after changing `EMBEDDING_MODEL`

Each ChromaDB collection is locked to the embedding dimension it was first created with. To switch models, delete the existing DB directory:

```bash
rm -rf chroma_db/
# Then re-ingest with the new model
```

### MCP client shows the server as failed / "connection closed"

Almost always the wrong interpreter. Run the exact command from your client config by hand —
the client swallows the traceback, the terminal does not:

```bash
/absolute/path/to/SEC-RAG-MCP/.venv/bin/python -m sec_rag.server
# ModuleNotFoundError: No module named 'sec_rag'   ->  wrong Python, see §11
```

A healthy start logs `SEC Filing Intelligence server started. Collection has N chunks.` to
stderr and then blocks waiting for stdio traffic.

### Ingestion reports `0 chunks` for every filing

The download succeeded and parsing produced nothing. Check which strategy is failing:

```python
from sec_rag import edgar_client
from sec_rag.parser import _parse_with_sec_parser, _parse_with_regex

html = edgar_client.get_filing_html(edgar_client.get_10k_filing("AAPL", year=2024))
print("html chars:", len(html))
print("sec-parser:", [(s.section_key, len(s.raw_text)) for s in _parse_with_sec_parser(html)])
print("regex     :", [(s.section_key, len(s.raw_text)) for s in _parse_with_regex(html)])
```

Both returning `[]` on a modern filing means heading detection missed. Headings are matched by
item number (`TARGET_SECTIONS[...]["heading"]` in `parser.py`) against short, title-typed
elements, because issuers split them by styling — Microsoft's Item 1A reaches the parser as
`'ITEM 1A. RIS'`. Print the candidates to see what the filing actually contains:

```python
import warnings, sec_parser as sp
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    for e in sp.Edgar10QParser().parse(html):
        if "Title" in type(e).__name__ and len(e.text) < 120:
            print(type(e).__name__, repr(e.text[:80]))
```

### `sec-parser` raises on a specific filing

Some older filings have non-standard HTML. The parser falls back to regex + BeautifulSoup
automatically. If both strategies fail you will see:

```
WARNING sec_rag.parser: All parsing strategies failed; returning empty section list
```

That filing produces 0 chunks. Try a different year for the same company.

The `UserWarning: Invalid section type for part1item1a` messages from `sec-parser` are expected
and suppressed — the library only ships a 10-Q parser, so it rejects 10-K-only items. Section
slicing is done in `parser.py`, not by `sec-parser`.

### `extract_financial_metrics` returns nulls or wrong figures

This depends on the edgartools XBRL API, which changed in 5.x — `Filing.ticker` and
`XBRL.get_concept()` no longer exist. `edgar_client._get()` uses
`xbrl.query().by_concept(f"us-gaap:{concept}", exact=True)`.

`exact=True` is load-bearing: the default is regex, so `"Assets"` also matches
`OtherAssetsCurrent` and `DeferredIncomeTaxAssetsNet` and you get a plausible but wrong number.
Values are pinned to `xbrl.period_of_report` because comparative prior years are reported
alongside the current one — via `period_end` for durations, `period_instant` for balance-sheet
items. Cross-check a known figure before trusting a new concept:

```python
from sec_rag import edgar_client
m = edgar_client.extract_xbrl_metrics(edgar_client.get_10k_filing("AAPL", year=2024), ticker="AAPL")
print(m.total_assets)   # 364980000000.0  — matches Apple's FY2024 balance sheet
```

### `ingest_filing` returns `"status": "error"`

Check the error message in the returned dict:

```python
result = ingest_filing(ticker="AAPL", year=1993)
print(result["error"])
# "No 10-K filing found for AAPL (year=1993)"
```

EDGAR digital filings start around 1993–1996 depending on company size. Use 2010+ for reliable HTML parsing.

### Evaluation scores are 0.0 for all queries

The DB must be populated before running `run_eval.py`. Check:

```python
from sec_rag.vectordb import VectorDB
print(VectorDB().count())   # must be > 0
```

### Port conflict when running `fastmcp dev`

```bash
fastmcp dev src/sec_rag/server.py --port 5174
```
