# ============================================================
# SEC-RAG-MCP - one-shot demo environment setup (Windows)
# Run from the SEC-RAG-MCP project root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_sec_rag_demo.ps1
# Safe to re-run; each step skips work already done.
# (ASCII-only file: Windows PowerShell 5.1 chokes on unicode dashes)
# ============================================================

$ErrorActionPreference = "Stop"

Write-Host "== SEC Filing Intelligence: demo setup ==" -ForegroundColor Cyan

# --- 1. Python 3.11+ check -----------------------------------
$pyver = & python --version 2>&1
Write-Host "Python: $pyver"
if ($pyver -notmatch "3\.(1[1-9]|[2-9][0-9])") {
    Write-Host "Need Python 3.11+. If you use Anaconda:  conda create -n secrag python=3.11" -ForegroundColor Yellow
    exit 1
}

# --- 2. Virtual environment ----------------------------------
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip --quiet

# --- 3. Install the package ----------------------------------
Write-Host "Installing package + dev extras (first run downloads PyTorch; be patient)..." -ForegroundColor Cyan
pip install -e ".[dev]" --quiet

# --- 4. .env -------------------------------------------------
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env - SEC_USER_AGENT uses the in-code default (your name/email)." -ForegroundColor Yellow
}

# --- 5. Pre-download the embedding model (~440 MB, one-time) --
# CRITICAL for the demo: never let this download happen live.
Write-Host "Warming embedding model cache (BGE-base-en-v1.5)..." -ForegroundColor Cyan
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5'); print('embedding model cached')"

# --- 6. Run unit tests ---------------------------------------
Write-Host "Running test suite..." -ForegroundColor Cyan
python -m pytest tests/ -q

# --- 7. Ingest demo filings (needs internet; ~2-5 min) --------
# AAPL two years -> enables the YoY comparison wow-moment.
Write-Host "Ingesting demo filings from SEC EDGAR..." -ForegroundColor Cyan
python ingest_demo.py

# --- 8. Smoke test -------------------------------------------
Write-Host "Final smoke test..." -ForegroundColor Cyan
python smoke_test.py --network

Write-Host ""
Write-Host "Setup complete. Next steps:" -ForegroundColor Green
Write-Host "  1. python demo_cli.py demo           # rehearse the fallback CLI flow"
Write-Host "  2. Connect an MCP client             # .mcp.json is ready for Claude Code; see QUICKSTART.md section 11"
Write-Host "  3. Re-run 'python smoke_test.py' the morning of the interview."
