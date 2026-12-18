"""The row shape every retrieval method returns."""

import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    source_url: str | None
    title: str
    page: int | None
    section: str | None
    text: str
    # Method-specific and NOT comparable across methods: ts_rank_cd for keyword, cosine
    # similarity for semantic. That is why hybrid fuses ranks (RRF), never scores.
    score: float
