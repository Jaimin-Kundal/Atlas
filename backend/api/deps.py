"""Shared FastAPI dependencies for infrastructure objects (overridable in tests)."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from backend.config import get_settings
from backend.database.session import get_sessionmaker
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.storage import ObjectStorage, make_storage
from backend.ingestion.tokens import BgeTokenCounter
from backend.rag.graph import QueryGraph, build_query_graph
from backend.rag.llm import make_chat_model
from backend.rag.nodes import GraphDeps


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


@lru_cache
def get_query_graph() -> QueryGraph:
    """Compiled once per process. Raises GenerationNotConfiguredError without GOOGLE_API_KEY
    (not cached, so setting the key and restarting is enough)."""
    settings = get_settings()
    deps = GraphDeps(
        sessions=get_sessionmaker(),
        embedder=get_query_embedder(),
        chat_model=make_chat_model(settings),
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        min_similarity=settings.evidence_min_similarity,
    )
    return build_query_graph(deps)
