"""Semantic retrieval: exact pgvector cosine search, tenant-filtered (ADR-006). USER-OWNED.

The query vector comes from the same bge-small model as the chunks (with the BGE query prefix).
`<=>` is pgvector's cosine distance (0 = same direction, 2 = opposite); similarity = 1 - distance.

There is deliberately no ANN index (HNSW/IVFFlat) on chunks.embedding, so Postgres computes the
distance to every chunk of the tenant: exact top-k, perfect recall. An HNSW index plus a tenant
filter can return fewer than k rows, because the filter is applied after the approximate search.
"""

from collections.abc import Sequence

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import EMBEDDING_DIM
from backend.retrieval.hits import ChunkHit

_SEMANTIC_SQL = text(
    """
    SELECT c.id AS chunk_id, c.document_id, d.source_id, d.source_url, d.title,
           c.page, c.section, c.text,
           c.embedding <=> CAST(:query_vector AS vector) AS distance
    FROM chunks AS c
    JOIN documents AS d ON d.organization_id = c.organization_id AND d.id = c.document_id
    WHERE c.organization_id = :organization_id
    ORDER BY distance, c.id
    LIMIT :limit
    """
).bindparams(bindparam("query_vector", type_=Vector(EMBEDDING_DIM)))


def search(
    db: Session, tenant: TenantContext, query_vector: Sequence[float], *, limit: int
) -> list[ChunkHit]:
    """Top `limit` chunks of the caller's organization nearest to `query_vector`, best first."""
    if len(query_vector) != EMBEDDING_DIM:
        raise ValueError(f"query vector has {len(query_vector)} dims, expected {EMBEDDING_DIM}")
    rows = db.execute(
        _SEMANTIC_SQL,
        {
            "query_vector": list(query_vector),
            "organization_id": tenant.organization_id,
            "limit": limit,
        },
    )
    hits = []
    for row in rows:
        fields = dict(row._mapping)
        distance = fields.pop("distance")
        hits.append(ChunkHit(**fields, score=1.0 - distance))
    return hits
