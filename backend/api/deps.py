"""Shared FastAPI dependencies for infrastructure objects (overridable in tests)."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from backend.config import get_settings
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.storage import ObjectStorage, make_storage
from backend.ingestion.tokens import BgeTokenCounter


@lru_cache
def get_storage() -> ObjectStorage:
    return make_storage(get_settings())


@lru_cache
def get_query_embedder() -> Embeddings:
    """One bge-small instance per process. The model itself loads on the first semantic query,
    so an API that only serves keyword search never holds it in memory (ADR-011)."""
    settings = get_settings()
    path = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    return BgeEmbeddings(path, dim=settings.embedding_dim)


@lru_cache
def get_query_token_counter() -> BgeTokenCounter:
    settings = get_settings()
    path = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    return BgeTokenCounter(path)
