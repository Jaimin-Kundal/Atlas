"""Retrieval service: keyword, semantic or hybrid (RRF) search with measured per-stage timings.

No LLM is involved. In M4 the LangGraph query graph calls keyword.search / semantic.search as
parallel nodes; here the stages run one after the other.
"""

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.ingestion.embeddings import BGE_QUERY_INSTRUCTION
from backend.retrieval import keyword, semantic
from backend.retrieval.hits import ChunkHit
from backend.retrieval.rrf import RRF_K, reciprocal_rank_fusion

# bge-small reads 512 tokens including [CLS] and [SEP]; longer input would be silently truncated.
MAX_QUERY_TOKENS = 510


class Method(StrEnum):
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class QueryTooLongError(ValueError):
    pass


@dataclass(frozen=True)
class RankedChunk:
    rank: int  # 1-based position in the final list
    hit: ChunkHit
    score: float  # keyword: ts_rank_cd, semantic: cosine similarity, hybrid: RRF score
    keyword_rank: int | None  # position in the keyword candidate list, if present
    semantic_rank: int | None
    similarity: float | None  # cosine similarity to the query, if found by semantic search


@dataclass(frozen=True)
class Timings:
    """Milliseconds per stage; None for stages the method did not run."""

    embed_ms: float | None
    keyword_ms: float | None
    semantic_ms: float | None
    fusion_ms: float | None
    total_ms: float


@dataclass(frozen=True)
class RetrievalResult:
    method: Method
    results: list[RankedChunk]
    timings: Timings


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def retrieve(
    db: Session,
    tenant: TenantContext,
    query: str,
    *,
    method: Method,
    top_k: int,
    embedder: Embeddings,
    count_tokens: Callable[[str], int],
    candidates: int = 20,
    rrf_k: int = RRF_K,
) -> RetrievalResult:
    started = time.perf_counter()
    keyword_hits: list[ChunkHit] | None = None
    semantic_hits: list[ChunkHit] | None = None
    embed_ms = keyword_ms = semantic_ms = fusion_ms = None

    check_query_length(query, method, count_tokens)
    uses_model = method in (Method.SEMANTIC, Method.HYBRID)

    if method in (Method.KEYWORD, Method.HYBRID):
        t = time.perf_counter()
        keyword_hits = keyword.search(db, tenant, query, limit=candidates)
        keyword_ms = _ms_since(t)

    if uses_model:
        t = time.perf_counter()
        vector = embedder.embed_query(query)
        embed_ms = _ms_since(t)
        t = time.perf_counter()
        semantic_hits = semantic.search(db, tenant, vector, limit=candidates)
        semantic_ms = _ms_since(t)

    t = time.perf_counter()
    results = rank_results(method, keyword_hits, semantic_hits, top_k=top_k, rrf_k=rrf_k)
    if method is Method.HYBRID:
        fusion_ms = _ms_since(t)
    timings = Timings(embed_ms, keyword_ms, semantic_ms, fusion_ms, _ms_since(started))
    return RetrievalResult(method, results, timings)


def check_query_length(query: str, method: Method, count_tokens: Callable[[str], int]) -> None:
    """Reject, before any work, a query the model would silently truncate (semantic/hybrid)."""
    uses_model = method in (Method.SEMANTIC, Method.HYBRID)
    if uses_model and count_tokens(BGE_QUERY_INSTRUCTION + query) > MAX_QUERY_TOKENS:
        raise QueryTooLongError(f"query exceeds {MAX_QUERY_TOKENS} model tokens")


def rank_results(
    method: Method,
    keyword_hits: list[ChunkHit] | None,
    semantic_hits: list[ChunkHit] | None,
    *,
    top_k: int,
    rrf_k: int = RRF_K,
) -> list[RankedChunk]:
    """Final ranking: one method's own list, or RRF of both for hybrid. Shared with M4's graph."""
    if method is Method.HYBRID:
        by_id = {hit.chunk_id: hit for hit in (keyword_hits or []) + (semantic_hits or [])}
        fused = reciprocal_rank_fusion(
            {
                "keyword": [h.chunk_id for h in keyword_hits or []],
                "semantic": [h.chunk_id for h in semantic_hits or []],
            },
            k=rrf_k,
            top_n=top_k,
        )
        ranked = [(by_id[f.chunk_id], f.score) for f in fused]
    else:
        single = keyword_hits if method is Method.KEYWORD else semantic_hits
        ranked = [(hit, hit.score) for hit in (single or [])[:top_k]]

    keyword_ranks = _rank_map(keyword_hits)
    semantic_ranks = _rank_map(semantic_hits)
    similarities = {hit.chunk_id: hit.score for hit in semantic_hits or []}
    return [
        RankedChunk(
            rank=position,
            hit=hit,
            score=score,
            keyword_rank=keyword_ranks.get(hit.chunk_id),
            semantic_rank=semantic_ranks.get(hit.chunk_id),
            similarity=similarities.get(hit.chunk_id),
        )
        for position, (hit, score) in enumerate(ranked, start=1)
    ]


def _rank_map(hits: list[ChunkHit] | None) -> dict[uuid.UUID, int]:
    return {hit.chunk_id: rank for rank, hit in enumerate(hits or [], start=1)}
