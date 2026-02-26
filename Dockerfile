FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer caching)
COPY pyproject.toml .
RUN pip install --no-cache-dir .

# Copy source code
COPY src/ src/

# Create data directories
RUN mkdir -p data/filings chroma_db

# Environment defaults (override via docker run -e or .env file)
ENV SEC_USER_AGENT="sec-filing-intelligence user@domain.com"
ENV RAG_DATA_DIR=/app/data/filings
ENV RAG_DB_DIR=/app/chroma_db
ENV EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ENV CHUNK_SIZE=512
ENV CHUNK_OVERLAP=50
ENV N_RESULTS=10

EXPOSE 8000

# Run the MCP server
CMD ["python", "-m", "sec_rag.server"]
