"""Typed state of the query graph (LangGraph StateGraph).

One state object per request, created by the endpoint from authenticated server context and
discarded afterwards. The graph has no checkpointer, so nothing is shared between requests or
tenants.
"""

import uuid
from typing import Annotated, TypedDict

from backend.auth.deps import TenantContext
from backend.rag.evidence import EvidenceDecision
from backend.retrieval.hits import ChunkHit
from backend.retrieval.service import Method, RankedChunk


def merge_timings(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    """Reducer: parallel branches each add their own timing keys."""
    return {**left, **right}


class QueryState(TypedDict, total=False):
    # Input (set once by the endpoint; the tenant is a frozen dataclass from the verified token).
    tenant: TenantContext
    query: str
    method: Method
    top_k: int

    # Retrieval. Separate keys, so the parallel hybrid branches never write the same field.
    keyword_hits: list[ChunkHit]
    semantic_hits: list[ChunkHit]
    context: list[RankedChunk]
    evidence: EvidenceDecision

    # Generation.
    raw_output: str | None  # None if the model call failed
    generation_error: str | None
    usage: dict[str, int] | None  # input/output token counts reported by the model

    # Result.
    answer: str
    cited_chunk_ids: list[uuid.UUID]
    abstain_reason: str | None  # None = a validated, cited answer

    timings: Annotated[dict[str, float], merge_timings]
