"""POST /retrieve: ranked chunks for a query, without any LLM (keyword, semantic or hybrid)."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session

from backend.api.deps import get_query_embedder, get_query_token_counter
from backend.api.quotas import retrieve_quota
from backend.api.schemas import (
    RetrievalTimings,
    RetrievedChunkOut,
    RetrieveRequest,
    RetrieveResponse,
)
from backend.auth.deps import CurrentTenant
from backend.config import Settings, get_settings
from backend.database.session import get_db
from backend.ingestion.tokens import BgeTokenCounter
from backend.retrieval.service import Method, QueryTooLongError, RankedChunk, retrieve

router = APIRouter(tags=["retrieval"])

EXCERPT_CHARS = 400


def make_excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """First `limit` characters, cut at a word boundary, with an ellipsis if shortened.

    Display only: the full chunk text stays in the database and is what M4 sends to the model.
    """
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]  # don't end mid-word
    return cut.rstrip() + "…"


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_chunks(
    body: RetrieveRequest,
    tenant: CurrentTenant,  # the only source of the organization: verified token + DB user
    _quota: Annotated[None, Depends(retrieve_quota)],  # after auth, before any work
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    embedder: Annotated[Embeddings, Depends(get_query_embedder)],
    counter: Annotated[BgeTokenCounter, Depends(get_query_token_counter)],
) -> RetrieveResponse:
    try:
        result = retrieve(
            db,
            tenant,
            body.query,
            method=Method(body.method),
            top_k=body.top_k,
            embedder=embedder,
            count_tokens=counter.count,
            candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
        )
    except QueryTooLongError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    return RetrieveResponse(
        query=body.query,
        method=result.method.value,
        results=[to_chunk_out(r) for r in result.results],
        timings=RetrievalTimings(**vars(result.timings)),
    )


def to_chunk_out(r: RankedChunk) -> RetrievedChunkOut:
    return RetrievedChunkOut(
        rank=r.rank,
        chunk_id=r.hit.chunk_id,
        document_id=r.hit.document_id,
        source_id=r.hit.source_id,
        source_url=r.hit.source_url,
        title=r.hit.title,
        page=r.hit.page,
        section=r.hit.section,
        excerpt=make_excerpt(r.hit.text),
        score=r.score,
        keyword_rank=r.keyword_rank,
        semantic_rank=r.semantic_rank,
    )
