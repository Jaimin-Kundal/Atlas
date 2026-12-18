"""POST /search: a cited answer from the caller's own documents, or an explicit abstention."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.api.deps import get_query_graph, get_query_token_counter
from backend.api.quotas import search_quota
from backend.api.retrieve import to_chunk_out
from backend.api.schemas import CitationOut, SearchRequest, SearchResponse, TokenUsage
from backend.auth.deps import CurrentTenant
from backend.config import Settings, get_settings
from backend.ingestion.tokens import BgeTokenCounter
from backend.rag.graph import QueryGraph, run_query
from backend.rag.prompt import source_labels
from backend.retrieval.service import Method, QueryTooLongError, check_query_length

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search(
    body: SearchRequest,
    tenant: CurrentTenant,  # the only source of the organization
    _quota: Annotated[None, Depends(search_quota)],  # after auth, before any work
    settings: Annotated[Settings, Depends(get_settings)],
    counter: Annotated[BgeTokenCounter, Depends(get_query_token_counter)],
    graph: Annotated[QueryGraph, Depends(get_query_graph)],
) -> SearchResponse:
    method = Method(body.method)
    try:
        check_query_length(body.query, method, counter.count)
    except QueryTooLongError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None

    state = run_query(graph, tenant, body.query, method=method, top_k=body.top_k)

    context = state["context"]
    by_id = {c.hit.chunk_id: c for c in context}
    label_of = {chunk_id: label for label, chunk_id in source_labels(context).items()}
    citations = [
        CitationOut(
            label=label_of[chunk_id],
            chunk_id=chunk_id,
            document_id=by_id[chunk_id].hit.document_id,
            source_id=by_id[chunk_id].hit.source_id,
            source_url=by_id[chunk_id].hit.source_url,
            title=by_id[chunk_id].hit.title,
            page=by_id[chunk_id].hit.page,
            section=by_id[chunk_id].hit.section,
        )
        for chunk_id in state["cited_chunk_ids"]
    ]
    model_called = "raw_output" in state
    usage = state.get("usage")
    evidence = state["evidence"]
    return SearchResponse(
        query=body.query,
        method=method.value,
        answer=state["answer"],
        abstained=state["abstain_reason"] is not None,
        abstain_reason=state["abstain_reason"],
        citations=citations,
        sources=[to_chunk_out(c) for c in context],
        evidence=evidence.reason,
        best_similarity=evidence.best_similarity,
        model=settings.gemini_model if model_called else None,
        usage=TokenUsage(**usage) if usage else None,
        timings=state["timings"],
    )
