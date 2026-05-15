"""Embedding model wrapper — swappable via EMBEDDING_MODEL env var.

Wraps sentence-transformers and provides a thin abstraction so we can
swap between BGE-base, MiniLM, Fin-E5, etc. without touching other modules.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Union

from sentence_transformers import SentenceTransformer

from . import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_model(model_name: str | None = None) -> SentenceTransformer:
    """Return (and cache) a SentenceTransformer model.

    Args:
        model_name: HuggingFace model name. Defaults to EMBEDDING_MODEL config.

    Returns:
        Loaded SentenceTransformer instance.
    """
    name = model_name or config.EMBEDDING_MODEL
    logger.info("Loading embedding model: %s", name)
    return SentenceTransformer(name)


def embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Embed a list of texts.

    Args:
        texts: Texts to embed.
        model_name: Model to use, defaults to configured model.

    Returns:
        List of embedding vectors.
    """
    model = get_model(model_name)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Embed a single query string.

    For BGE models the query should be prefixed with 'Represent this sentence:'.
    """
    model = get_model(model_name)
    name = model_name or config.EMBEDDING_MODEL
    if "bge" in name.lower():
        query = f"Represent this sentence: {query}"
    embedding = model.encode(query, normalize_embeddings=True, show_progress_bar=False)
    return embedding.tolist()
