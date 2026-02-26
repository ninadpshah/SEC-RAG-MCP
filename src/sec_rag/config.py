"""Configuration module — all settings driven by environment variables with sensible defaults."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# SEC EDGAR identity (required by SEC ToS)
SEC_USER_AGENT: str = os.getenv("SEC_USER_AGENT", "sec-filing-intelligence ninadpshah2@gmail.com")

# Storage paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR: Path = Path(os.getenv("RAG_DATA_DIR", str(BASE_DIR / "data" / "filings")))
DB_DIR: Path = Path(os.getenv("RAG_DB_DIR", str(BASE_DIR / "chroma_db")))

# ChromaDB
COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION", "sec_filings")

# Chunking
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# Embedding
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# Retrieval
N_RESULTS: int = int(os.getenv("N_RESULTS", "10"))

# Default tickers
DEFAULT_TICKERS: list[str] = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]

# Supported filing types and sections
SUPPORTED_FORM_TYPES: list[str] = ["10-K"]
SECTION_MAP: dict[str, str] = {
    "item_1": "Business Description",
    "item_1a": "Risk Factors",
    "item_3": "Legal Proceedings",
    "item_7": "Management Discussion and Analysis",
    "item_8": "Financial Statements",
}
SECTION_ALIASES: dict[str, str] = {
    "business": "item_1",
    "risk_factors": "item_1a",
    "risks": "item_1a",
    "legal": "item_3",
    "mda": "item_7",
    "management": "item_7",
    "financials": "item_8",
}


def ensure_dirs() -> None:
    """Create required directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)
