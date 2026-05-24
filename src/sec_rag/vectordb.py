"""ChromaDB vector store interface.

Handles collection init, document upsert, semantic + filtered queries,
and CRUD operations for SEC filing chunks.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from . import config
from .models import ChunkMetadata, DocumentChunk, SearchResult

logger = logging.getLogger(__name__)


class VectorDB:
    """Wrapper around a ChromaDB persistent collection for SEC filings."""

    def __init__(
        self,
        db_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        db_path = db_dir or str(config.DB_DIR)
        col_name = collection_name or config.COLLECTION_NAME
        model_name = embedding_model or config.EMBEDDING_MODEL

        config.ensure_dirs()

        self._client = chromadb.PersistentClient(path=db_path)
        self._ef = SentenceTransformerEmbeddingFunction(model_name=model_name, normalize_embeddings=True)
        self._collection = self._client.get_or_create_collection(
            name=col_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorDB initialized: collection=%s, db=%s, model=%s",
            col_name, db_path, model_name,
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert a list of chunks into the collection.

        Returns:
            Number of chunks upserted.
        """
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.embed_text for c in chunks]
        metadatas = [_serialize_metadata(c.metadata) for c in chunks]

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.debug("Upserted %d chunks", len(chunks))
        return len(chunks)

    def delete_filing(self, ticker: str, fiscal_year: int) -> int:
        """Delete all chunks for a specific filing.

        Returns:
            Number of chunks deleted.
        """
        results = self._collection.get(
            where={"$and": [{"ticker": ticker}, {"fiscal_year": fiscal_year}]},
            include=[],
        )
        ids = results.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
            logger.info("Deleted %d chunks for %s %s", len(ids), ticker, fiscal_year)
        return len(ids)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        n_results: int = 10,
        where: Optional[dict] = None,
    ) -> list[SearchResult]:
        """Run a semantic search with optional metadata filtering.

        Args:
            query_text: Natural-language query.
            n_results: Max number of results.
            where: ChromaDB where-clause dict for metadata filtering.

        Returns:
            List of SearchResult objects, ordered by relevance.
        """
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, max(1, self._collection.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        try:
            raw = self._collection.query(**kwargs)
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            return []

        results: list[SearchResult] = []
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            score = 1.0 - float(dist)  # cosine distance → similarity
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=doc,
                    score=round(score, 4),
                    ticker=meta.get("ticker", ""),
                    company_name=meta.get("company_name", ""),
                    filing_date=meta.get("filing_date", ""),
                    fiscal_year=int(meta.get("fiscal_year", 0)),
                    section=meta.get("section", ""),
                    section_display=meta.get("section_display", ""),
                    element_type=meta.get("element_type", "narrative"),
                )
            )

        return results

    def query_section(
        self,
        query_text: str,
        section: str,
        ticker: Optional[str] = None,
        n_results: int = 10,
    ) -> list[SearchResult]:
        """Convenience method: search within a specific section."""
        from .config import SECTION_ALIASES

        resolved_section = SECTION_ALIASES.get(section.lower(), section.lower())
        where_clause: dict[str, Any] = {"section": resolved_section}

        if ticker:
            where_clause = {
                "$and": [
                    {"section": resolved_section},
                    {"ticker": ticker.upper()},
                ]
            }

        return self.query(query_text, n_results=n_results, where=where_clause)
