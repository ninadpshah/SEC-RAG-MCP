# SEC EDGAR RAG MCP Server — Project Plan

## Project Overview

**Project Name:** `sec-filing-intelligence` — An MCP Server with RAG Pipeline for SEC EDGAR Financial Filings

**One-liner for your resume:** Built an MCP server with a RAG pipeline over SEC EDGAR 10-K filings using FastMCP, ChromaDB, and finance-specific embeddings, featuring section-aware chunking, Loughran-McDonald sentiment analysis, temporal filing comparison, and evaluation harnesses benchmarked against FinanceBench.

**Why this project matters for your target roles:**

| Target Role | What This Demonstrates |
|-------------|----------------------|
| **Data Scientist** | Financial NLP, embedding model experiments, sentiment analysis, evaluation harnesses (Recall@K, MRR), experiment tracking, domain-specific model selection |
| **Data Analyst** | SEC filing structure expertise, metadata schema design, trend analysis across filings, stakeholder-ready visualizations, structured data extraction from unstructured documents |
| **Data Engineer** | ETL pipeline (EDGAR API → parse → chunk → embed → store), vector DB management, config-driven architecture, automated ingestion, Docker deployment, testing |

**Target employers this speaks to:** S&P Global/Kensho, AlphaSense, Bloomberg, Refinitiv/LSEG, Two Sigma, Citadel, Point72, JPMorgan, Wells Fargo, Ramp, and any fintech company using NLP on financial documents.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    MCP Client                            │
│          (Claude Desktop / Cursor / Custom)               │
└──────────────────────┬──────────────────────────────────┘
                       │ MCP Protocol (stdio/SSE)
┌──────────────────────▼──────────────────────────────────┐
│               FastMCP Server (server.py)                  │
│                                                           │
│  Tools:                         Resources:                │
│  ├─ search_filings              ├─ sec://status           │
│  ├─ search_by_section           ├─ sec://companies        │
│  ├─ compare_filings_yoy         ├─ sec://filings/{ticker} │
│  ├─ get_risk_sentiment          └─ sec://metrics/{ticker} │
│  ├─ extract_financial_metrics                             │
│  ├─ ingest_filing               Prompts:                  │
│  └─ list_filings                ├─ filing_analysis        │
│                                 ├─ risk_comparison        │
│                                 └─ earnings_deep_dive     │
└──────────┬──────────────┬─────────────────┬──────────────┘
           │              │                 │
┌──────────▼────────┐ ┌──▼──────────────┐ ┌▼──────────────────┐
│  RAG Pipeline      │ │ EDGAR Client    │ │ Analytics Engine   │
│                    │ │                 │ │                    │
│  ChromaDB          │ │ edgartools      │ │ FinBERT Sentiment  │
│  BGE-base / Fin-E5 │ │ sec-parser      │ │ Loughran-McDonald  │
│  Metadata Filter   │ │ XBRL extraction │ │ YoY Comparison     │
│  Hybrid Search     │ │ Rate limiter    │ │ Metric Extraction  │
└────────────────────┘ └─────────────────┘ └────────────────────┘
```

---

## Project Structure

```
sec-filing-intelligence/
├── src/
│   └── sec_rag/
│       ├── __init__.py
│       ├── server.py          # FastMCP instance + tool/resource/prompt defs
│       ├── config.py          # Env-var config with defaults
│       ├── edgar_client.py    # SEC EDGAR API wrapper (edgartools)
│       ├── parser.py          # HTML section extraction (sec-parser)
│       ├── chunker.py         # Structure-aware chunking with metadata
│       ├── vectordb.py        # ChromaDB init, query, CRUD
│       ├── embeddings.py      # Embedding model wrapper (swappable)
│       ├── sentiment.py       # FinBERT + Loughran-McDonald scoring
│       ├── comparator.py      # Year-over-year filing comparison
│       └── models.py          # Pydantic models for tool I/O
├── tests/
│   ├── test_server.py         # In-memory MCP tests via FastMCP Client
│   ├── test_chunker.py        # Chunking logic unit tests
│   ├── test_parser.py         # Section extraction tests
│   ├── test_sentiment.py      # Sentiment scoring validation
│   └── test_vectordb.py       # Vector store integration tests
├── eval/
│   ├── golden_queries.json    # 30+ evaluation query-answer pairs
│   ├── run_eval.py            # Compute Recall@K, MRR, Precision@K
│   ├── run_experiments.py     # Compare chunk sizes, models, etc.
│   └── results/               # Experiment outputs and metrics
├── data/
│   └── filings/               # Downloaded SEC filings (gitignored)
├── chroma_db/                 # Persistent vector storage (gitignored)
├── notebooks/
│   ├── 01_eda_filings.ipynb   # Exploratory analysis of filing structure
│   └── 02_sentiment_analysis.ipynb  # Sentiment trends visualization
├── pyproject.toml
├── Dockerfile
├── .env.example
└── README.md
```

---

## Phase 1: EDGAR Data Pipeline (Days 1–3)

**Goal:** Reliably download, parse, and extract clean sections from 10-K filings.

### 1.1 Dependencies

```toml
[project]
name = "sec-filing-intelligence"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "fastmcp>=3.0",
    "chromadb>=0.6.0",
    "sentence-transformers>=3.0",
    "edgartools>=2.0",
    "sec-parser>=0.60",
    "beautifulsoup4>=4.12",
    "pydantic>=2.0",
    "python-dotenv>=1.0",
    "transformers>=4.40",       # for FinBERT
    "pandas>=2.0",
]

[project.optional-dependencies]
dev = ["pytest", "pytest-asyncio", "ruff", "jupyter"]
```

### 1.2 EDGAR Client (`edgar_client.py`)

| Task | Implementation | Details |
|------|---------------|---------|
| Ticker → CIK mapping | `edgartools` `Company()` | Handles lookup + caching automatically |
| Filing download | `company.get_filings(form="10-K")` | Filter by date range, returns filing objects |
| Rate limiting | Built into `edgartools` | Respects SEC's 10 req/sec limit |
| User-Agent | Config via env var | `SEC_USER_AGENT="YourName email@domain.com"` |
| XBRL extraction | `filing.xbrl()` → DataFrame | Revenue, net income, EPS, total assets as structured data |

**Start with 5 well-known companies:** AAPL, MSFT, GOOG, AMZN, TSLA — their filings are well-formatted and cover diverse industries.

### 1.3 Section Parser (`parser.py`)

Extract these key 10-K sections using `sec-parser`:

| Section | Item | Why It Matters for RAG |
|---------|------|----------------------|
| Business Description | Item 1 | Company overview, products, competitive landscape |
| Risk Factors | Item 1A | Highest NLP value — unique language, changes signal events |
| MD&A | Item 7 | Management's qualitative narrative on financials |
| Financial Statements | Item 8 | Extract via XBRL, not text (precision matters) |
| Legal Proceedings | Item 3 | Litigation signals, useful for sentiment |

**Fallback strategy:** If `sec-parser` fails on a filing (some older HTMLs are messy), fall back to regex-based extraction matching `ITEM\s*1A` patterns, then to BeautifulSoup heading detection.

### 1.4 Configuration (`config.py`)

```python
# All configurable via environment variables
SEC_USER_AGENT = "sec-filing-intelligence ninadpshah2@gmail.com"
DATA_DIR = "./data/filings"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "sec_filings"
CHUNK_SIZE = 512          # tokens, optimized for financial text
CHUNK_OVERLAP = 50        # ~10% overlap
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"  # default, swappable
N_RESULTS = 10
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
```

### 1.5 Deliverables Checklist

- [ ] `edgar_client.py` downloads 10-K filings for any ticker + date range
- [ ] `parser.py` extracts Items 1, 1A, 3, 7 as clean text from HTML
- [ ] XBRL extraction returns structured financial metrics as dict/DataFrame
- [ ] 5 companies × 3 years = 15 filings downloaded and parsed successfully
- [ ] Unit tests validate section extraction on at least 3 different filing formats
- [ ] Rate limiting verified (no SEC blocks during testing)

---

## Phase 2: Structure-Aware Chunking + Vector Store (Days 4–6)

**Goal:** Chunk financial text intelligently and store with rich metadata for filtered retrieval.

### 2.1 Chunking Strategy

Financial documents are structurally different from general text. Follow these rules:

**Rule 1: Never split across 10-K Item boundaries.**
Each chunk belongs to exactly one section (Risk Factors, MD&A, etc.).

**Rule 2: Chunk by structural elements within sections.**
Individual risk factors, paragraphs, and tables are natural chunk boundaries.

**Rule 3: Target 512–1,024 tokens per chunk.**
Research shows 512-token chunks achieve ~88% recall on financial documents. Below 256 tokens, chunks lose critical context like "as compared to the prior year."

**Rule 4: Keep tables intact with their headers.**
Convert HTML tables to Markdown before embedding — raw HTML table markup has near-zero semantic value for retrieval.

**Rule 5: Prepend metadata to chunk text before embedding.**
This delivers 10-20% precision improvement:
```
[Ticker: AAPL] [Year: 2024] [Section: Risk Factors] [Filing: 10-K]
The Company is subject to complex and changing laws and regulations...
```

### 2.2 Metadata Schema Per Chunk

```python
{
    # Filing-level metadata
    "ticker": "AAPL",
    "company_name": "Apple Inc.",
    "cik": "0000320193",
    "filing_type": "10-K",
    "filing_date": "2024-11-01",
    "fiscal_year": 2024,
    "accession_number": "0000320193-24-000123",

    # Chunk-level metadata
    "section": "risk_factors",          # item_1, item_1a, item_3, item_7
    "section_display": "Item 1A - Risk Factors",
    "chunk_index": 7,
    "total_chunks": 45,
    "element_type": "narrative",        # narrative | table | list
    "word_count": 234,

    # Extracted attributes
    "has_financial_figures": True,       # contains $ amounts or %
    "mentions_litigation": False,
    "mentions_regulation": True,
    "key_topics": "supply chain, China, tariffs",
}
```

### 2.3 ChromaDB Setup (`vectordb.py`)

```python
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

ef = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-base-en-v1.5")
collection = client.get_or_create_collection(
    "sec_filings",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}
)
```

Key ChromaDB queries your tools will use:

```python
# Semantic search with section filter
results = collection.query(
    query_texts=["supply chain risk exposure"],
    n_results=10,
    where={"section": "risk_factors"}
)

# Multi-filter: specific company + year + section
results = collection.query(
    query_texts=["revenue growth drivers"],
    n_results=5,
    where={
        "$and": [
            {"ticker": "AAPL"},
            {"fiscal_year": {"$gte": 2022}},
            {"section": {"$in": ["item_7", "item_1"]}}
        ]
    }
)
```

### 2.4 Deliverables Checklist

- [ ] Chunker splits 10-K sections into 512-token structure-aware chunks
- [ ] Tables converted to Markdown before chunking
- [ ] Metadata prepended to chunk text before embedding
- [ ] 15 filings (5 companies × 3 years) ingested into ChromaDB
- [ ] Metadata filtering works: by ticker, year, section, element type
- [ ] Unit tests for chunking edge cases: very short sections, tables-only sections, missing items

---

## Phase 3: MCP Server + Core Tools (Days 7–9)

**Goal:** FastMCP server with 6 tools, 3 resources, and 3 prompts — fully functional from Claude Desktop.

### 3.1 Server with Lifespan Management (`server.py`)

```python
from fastmcp import FastMCP
from fastmcp.server.lifespan import lifespan

@lifespan
async def app_lifespan(server):
    # Initialize ChromaDB, embedding model, sentiment models at startup
    db = VectorDB(config)
    sentiment = SentimentAnalyzer()
    yield {"db": db, "sentiment": sentiment}

mcp = FastMCP("SEC Filing Intelligence", lifespan=app_lifespan)
```

### 3.2 Tools Reference

| Tool | Purpose | Key Parameters | Complexity |
|------|---------|---------------|------------|
| `search_filings` | Semantic search across all ingested filings | `query`, `n_results`, `ticker_filter`, `year_filter`, `section_filter` | Core |
| `search_by_section` | Search within a specific 10-K item | `query`, `section` (enum: risk_factors, mda, business, legal), `ticker` | Core |
| `compare_filings_yoy` | Compare same section across consecutive years | `ticker`, `section`, `year1`, `year2` | Differentiator |
| `get_risk_sentiment` | Sentiment scores for a company's risk factors | `ticker`, `fiscal_year`, `return_breakdown` | Differentiator |
| `ingest_filing` | Download + parse + chunk + embed a new filing | `ticker`, `filing_type`, `year` | Core |
| `list_filings` | Show all ingested filings with metadata | `ticker_filter` | Core |

### 3.3 Resources

```python
@mcp.resource("sec://status")
def system_status() -> dict:
    """RAG system status: document count, model info, companies indexed."""

@mcp.resource("sec://companies")
def indexed_companies() -> dict:
    """List all companies with filing counts and year ranges."""

@mcp.resource("sec://filings/{ticker}")
def company_filings(ticker: str) -> dict:
    """All filings for a specific company with chunk counts per section."""
```

### 3.4 Prompts

```python
@mcp.prompt
def filing_analysis(context: str, ticker: str, year: int) -> str:
    """Structured prompt: analyze a company's 10-K filing for key insights,
    risks, and strategic direction."""

@mcp.prompt
def risk_comparison(context_a: str, context_b: str, ticker: str) -> str:
    """Compare risk factors between two years, highlighting additions,
    removals, and language changes."""

@mcp.prompt
def earnings_deep_dive(mda_context: str, xbrl_metrics: str) -> str:
    """Combine narrative MD&A with structured XBRL data for comprehensive
    earnings analysis."""
```

### 3.5 Claude Desktop Integration

```json
{
  "mcpServers": {
    "sec-filing-intelligence": {
      "command": "python",
      "args": ["-m", "sec_rag.server"],
      "env": {
        "SEC_USER_AGENT": "YourName email@domain.com",
        "RAG_DATA_DIR": "./data/filings",
        "RAG_DB_DIR": "./chroma_db"
      }
    }
  }
}
```

### 3.6 Deliverables Checklist

- [ ] All 6 tools callable from Claude Desktop or via FastMCP Client
- [ ] `search_filings` returns relevant chunks with source metadata
- [ ] `search_by_section` filters correctly to one section type
- [ ] `ingest_filing` downloads, parses, chunks, and embeds end-to-end
- [ ] Resources return accurate system status and company info
- [ ] Tests pass using FastMCP's in-memory Client

---

## Phase 4: Analytics — Sentiment + Temporal Comparison (Days 10–12)

**Goal:** This is what separates your project from generic RAG demos. Build two features grounded in financial research.

### 4.1 Sentiment Analysis (`sentiment.py`)

**Two complementary approaches:**

**Approach A — Loughran-McDonald Dictionary:**
The financial NLP standard. Classifies words into 6 categories: negative, positive, litigious, uncertainty, constraining, superfluous. Returns section-level scores.

```python
# Output per section:
{
    "ticker": "AAPL",
    "year": 2024,
    "section": "risk_factors",
    "lm_scores": {
        "negative": 0.082,
        "positive": 0.023,
        "litigious": 0.031,
        "uncertainty": 0.045,
        "constraining": 0.019,
    },
    "net_sentiment": -0.059,    # positive - negative
    "total_words": 12450,
}
```

**Approach B — FinBERT (stretch goal):**
Transformer-based sentiment model fine-tuned on financial text. Provides sentence-level positive/negative/neutral classification. Use `ProsusAI/finbert` from HuggingFace.

**Why this matters in interviews:** A 2025 study confirmed that sentiment scores from 10-K risk factors have predictive power for one-week-ahead stock index returns. You can reference this directly.

### 4.2 Year-over-Year Filing Comparison (`comparator.py`)

**Inspired by the "Lazy Prices" paper (Cohen, Malloy & Nguyen, 2018):**
Companies that significantly changed their filing language experienced subsequent negative returns. A portfolio based on this signal earned ~22% annually.

**Your implementation:**

```python
def compare_filings_yoy(ticker: str, section: str, year1: int, year2: int) -> dict:
    """
    Compare same section across two years.

    Returns:
    - cosine_similarity: float (0-1, embedding similarity of full sections)
    - added_chunks: list of chunks present in year2 but not year1
    - removed_chunks: list of chunks present in year1 but not year2
    - sentiment_delta: change in Loughran-McDonald scores
    - key_changes_summary: LLM-generated summary of material changes
    """
```

**Output example:**
```json
{
    "ticker": "TSLA",
    "section": "risk_factors",
    "year1": 2023,
    "year2": 2024,
    "cosine_similarity": 0.847,
    "change_magnitude": "moderate",
    "sentiment_delta": {
        "negative": +0.015,
        "litigious": +0.008,
        "uncertainty": -0.003
    },
    "new_risk_topics": ["AI regulation", "autonomous vehicle liability"],
    "removed_risk_topics": ["COVID-19 supply chain"],
    "chunks_added": 4,
    "chunks_removed": 2
}
```

### 4.3 Deliverables Checklist

- [ ] Loughran-McDonald sentiment scoring works on all ingested filings
- [ ] Sentiment scores computed per section per filing
- [ ] `compare_filings_yoy` tool returns similarity scores + change analysis
- [ ] New/removed risk topics automatically detected
- [ ] Notebook visualizing sentiment trends across years for 2-3 companies
- [ ] (Stretch) FinBERT sentence-level sentiment integrated as an option

---

## Phase 5: Evaluation Harness (Days 13–15)

**Goal:** Quantitative evaluation of retrieval quality. This is the #1 differentiator for data science roles — it shows you measure things rigorously.

### 5.1 Golden Dataset (`eval/golden_queries.json`)

Create 30+ queries spanning different difficulty levels and types:

```json
[
    {
        "id": "q001",
        "query": "What are Apple's main supply chain risks?",
        "type": "factual_lookup",
        "difficulty": "easy",
        "expected_tickers": ["AAPL"],
        "expected_sections": ["risk_factors"],
        "expected_keywords": ["supply chain", "manufacturing", "China"],
        "expected_fiscal_years": [2024]
    },
    {
        "id": "q002",
        "query": "How did Tesla's regulatory risk exposure change between 2022 and 2024?",
        "type": "temporal_comparison",
        "difficulty": "hard",
        "expected_tickers": ["TSLA"],
        "expected_sections": ["risk_factors"],
        "expected_keywords": ["regulation", "autonomous", "safety"]
    },
    {
        "id": "q003",
        "query": "Which companies mention AI-related risks in their most recent filings?",
        "type": "cross_company",
        "difficulty": "medium",
        "expected_sections": ["risk_factors"],
        "expected_keywords": ["artificial intelligence", "AI", "machine learning"]
    },
    {
        "id": "q004",
        "query": "What drove Microsoft's revenue growth in fiscal 2024?",
        "type": "financial_analysis",
        "difficulty": "medium",
        "expected_tickers": ["MSFT"],
        "expected_sections": ["item_7"],
        "expected_keywords": ["cloud", "Azure", "revenue", "growth"]
    }
]
```

**Bonus:** Use FinanceBench (Patronus AI, HuggingFace) for standardized benchmarking — it has 10,231 annotated financial questions. GPT-4 Turbo with naive retrieval failed on 81% of them, so any meaningful improvement is highly demonstrable.

### 5.2 Retrieval Metrics

| Metric | What It Measures | Why It Matters |
|--------|-----------------|---------------|
| **Recall@K** (K=5,10) | Are relevant chunks in the top results? | Core retrieval quality |
| **MRR** | How high is the first relevant result? | User experience quality |
| **Precision@K** | What fraction of top-K are relevant? | Signal-to-noise ratio |
| **Section Accuracy** | Does section filtering return correct sections? | Metadata quality validation |
| **Latency (p50/p95)** | Query response time distribution | Production readiness |
| **Sentiment Correlation** | Does sentiment align with known events? | Analytics feature validation |

### 5.3 Experiments to Run

Run at least 4 experiments comparing key parameters:

| Experiment | Variable | Variations |
|-----------|----------|-----------|
| **Embedding Model** | `EMBEDDING_MODEL` | `bge-base-en-v1.5` vs `all-MiniLM-L6-v2` vs `bge-small-en-v1.5` |
| **Chunk Size** | `CHUNK_SIZE` | 256 vs 512 vs 1024 tokens |
| **Metadata Prepending** | Toggle on/off | With vs without `[Ticker: X][Section: Y]` prefix |
| **Section Filtering** | Pre-filter vs post-filter | ChromaDB `where` clause vs retrieve-all-then-filter |

**Log results to CSV with columns:** experiment_id, model, chunk_size, metadata_prepend, recall@5, recall@10, mrr, precision@5, avg_latency_ms, p95_latency_ms

This gives you concrete numbers for interviews: *"BGE-base at 512-token chunks with metadata prepending achieved 89% Recall@5 vs. 64% for MiniLM without metadata — a 39% improvement."*

### 5.4 Deliverables Checklist

- [ ] 30+ golden queries in `eval/golden_queries.json`
- [ ] `run_eval.py` computes all metrics automatically
- [ ] `run_experiments.py` runs parameter sweeps and logs results
- [ ] At least 4 experiments with documented results
- [ ] Results summary table in README with concrete numbers
- [ ] Latency benchmarks documented
- [ ] (Stretch) Benchmark against FinanceBench subset

---

## Phase 6: Polish, Deploy, Document (Days 16–18)

**Goal:** Production-ready packaging and documentation that impresses hiring managers.

### 6.1 Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install .
COPY src/ src/
COPY data/ data/
ENV SEC_USER_AGENT="sec-filing-intelligence user@domain.com"
EXPOSE 8000
CMD ["python", "-m", "sec_rag.server"]
```

### 6.2 README Structure

This is what recruiters and interviewers see first. Structure it to tell a story:

1. **Header + badges** — Project name, Python/MCP/ChromaDB badges, one-line description
2. **Problem statement** — "Analysts spend 40+ hours reading filings quarterly. This system automates extraction of material changes and emerging risk signals."
3. **Architecture diagram** — The ASCII diagram from this plan
4. **Quick start** — 4 commands: clone, install, configure `.env`, run
5. **Tools reference** — Table of all 6 MCP tools with example queries and sample output
6. **Technical decisions** — Why ChromaDB, why BGE-base, why structure-aware chunking (with numbers from your experiments)
7. **Evaluation results** — Table of metrics from Phase 5 experiments
8. **Sentiment analysis demo** — Screenshot or notebook showing sentiment trends
9. **Temporal comparison demo** — Example of YoY risk factor changes for TSLA
10. **References** — Cite the "Lazy Prices" paper, FinanceBench, Loughran-McDonald dictionary

### 6.3 Demo Notebook (`notebooks/02_sentiment_analysis.ipynb`)

Create a Plotly visualization showing:
- Sentiment score trends across years for 3-5 companies
- Risk factor similarity heatmap (company × year)
- New vs removed risk topics over time
- Bar chart of most common risk themes across all companies

This notebook doubles as interview demo material.

### 6.4 Deliverables Checklist

- [ ] Dockerfile builds and runs
- [ ] Claude Desktop JSON config tested
- [ ] README with all 10 sections above
- [ ] `.env.example` with all config options
- [ ] Demo notebook with Plotly visualizations
- [ ] GitHub repo with clean commits, proper `.gitignore`
- [ ] (Optional) 2-minute demo GIF/video in README

---

## Resume Bullet Points (Ready to Use)

### For Data Scientist Roles

> Built an MCP-based RAG pipeline over SEC EDGAR 10-K filings with evaluation harnesses measuring Recall@K and MRR, achieving 89% retrieval accuracy through finance-specific embedding selection and structure-aware chunking experiments on a curated dataset of 30+ golden queries.

> Developed temporal filing comparison and sentiment analysis features inspired by the "Lazy Prices" research, using Loughran-McDonald financial lexicon to automatically detect material changes in risk factor language across consecutive annual filings.

### For Data Analyst Roles

> Designed structured metadata extraction pipeline for SEC 10-K filings, enabling filtered semantic search across filing sections, companies, and fiscal years with interactive Plotly dashboards visualizing sentiment trends and risk factor evolution.

### For Data Engineer Roles

> Engineered end-to-end ETL pipeline ingesting SEC EDGAR filings (API → parse → chunk → embed → store) exposed via the MCP protocol, with Docker deployment, environment-driven configuration, automated testing, and structure-aware chunking achieving 88% recall on financial documents.

---

## Technical Decisions (Interview Talking Points)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Data Source | SEC EDGAR free APIs | No API key needed, 10 req/sec, 30+ years of filings. Shows you can work with government/regulatory data |
| Parsing | `sec-parser` + `edgartools` | Purpose-built for SEC HTML; regex fails on ~70% of filings due to inconsistent formatting |
| Chunking | Structure-aware, 512 tokens | Research shows 87.7% recall vs 75.9% for semantic chunking on financial docs |
| Embedding | BGE-base-en-v1.5 (default) | Strong baseline; swappable to Fin-E5 for financial domain lift |
| Vector Store | ChromaDB | Native metadata filtering for ticker/year/section queries; FAISS has zero metadata support |
| Sentiment | Loughran-McDonald dictionary | Financial NLP standard since 2011; domain-specific categories (litigious, uncertainty) that generic sentiment misses |
| YoY Comparison | Cosine similarity + diff | Grounded in "Lazy Prices" paper — filing language changes predict returns with ~22% annual alpha |
| Protocol | MCP over REST API | Standardized protocol compatible with Claude, Cursor, any MCP client |

---

## Stretch Goals (Ranked by Impact)

| Priority | Feature | Why It's Impressive |
|----------|---------|-------------------|
| 1 | **FinanceBench evaluation** | Industry-standard benchmark; GPT-4 failed 81% — any improvement is demonstrable |
| 2 | **Fin-E5 embedding experiment** | Finance-specific model shows 30% better retrieval than BGE; proves domain adaptation matters |
| 3 | **Hybrid search (BM25 + dense)** | 10-20% improvement on financial text; shows you understand retrieval beyond basic vector search |
| 4 | **Cross-encoder reranking** | Retrieve 50 → rerank to 5; up to 48% quality improvement |
| 5 | **XBRL structured queries** | Combine narrative RAG with precise financial metrics; dual retrieval path |
| 6 | **Streamlit dashboard** | Visual interface for non-technical stakeholders; shows product thinking |
| 7 | **CI/CD with GitHub Actions** | Auto-run tests + eval harness on every push; production engineering |

---

## Timeline Summary

| Phase | Days | Output |
|-------|------|--------|
| 1. EDGAR Data Pipeline | 1–3 | Download, parse, extract clean sections from 15 filings |
| 2. Chunking + Vector Store | 4–6 | Structure-aware chunks with rich metadata in ChromaDB |
| 3. MCP Server + Tools | 7–9 | 6 tools, 3 resources, 3 prompts working from Claude Desktop |
| 4. Analytics Features | 10–12 | Sentiment analysis + temporal filing comparison |
| 5. Evaluation Harness | 13–15 | 30+ golden queries, 4+ experiments, concrete metrics |
| 6. Polish + Deploy | 16–18 | Docker, README, notebooks, demo materials |

**Total: ~18 days of focused work → a portfolio project that directly demonstrates financial data science skills.**

The analytics features (sentiment + temporal comparison) and evaluation harness are what make this stand out from the dozens of generic RAG tutorials. Interviewers will remember "he benchmarked against FinanceBench and built features grounded in published financial research" over "he built another chatbot over documents."
