"""Keyword retrieval: PostgreSQL full-text search, tenant-filtered (ADR-007). USER-OWNED.

Two generated tsvector columns are searched (see backend/database/models.py):
* fts_english: stemmed, stopwords removed. Good for prose ("deploying" matches "deployment").
* fts_simple: every word verbatim. Catches identifiers and words English drops ("--all", "IS").

A chunk matches if either column matches; its score is the sum of both ts_rank_cd values, so a
chunk matching both ways ranks higher. ts_rank_cd is cover density ranking, NOT BM25.
"""

import re

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.retrieval.hits import ChunkHit

_KEYWORD_SQL = text(
    """
    WITH q AS (
        SELECT websearch_to_tsquery('english', :query) AS english,
               websearch_to_tsquery('simple', :query) AS simple
    )
    SELECT c.id AS chunk_id, c.document_id, d.source_id, d.source_url, d.title,
           c.page, c.section, c.text,
           ts_rank_cd(c.fts_english, q.english) + ts_rank_cd(c.fts_simple, q.simple) AS score
    FROM q, chunks AS c
    JOIN documents AS d ON d.organization_id = c.organization_id AND d.id = c.document_id
    WHERE c.organization_id = :organization_id
      AND (c.fts_english @@ q.english OR c.fts_simple @@ q.simple)
    ORDER BY score DESC, c.id
    LIMIT :limit
    """
)

# websearch_to_tsquery reads every leading "-" as NOT: "-verbose" means "chunks WITHOUT
# 'verbose'", "cpdctl -v" means "cpdctl but not v" ("--all" is NOT NOT all, right by accident).
# Users of a docs search type CLI flags far more often than exclusions, so dashes at the start
# of a word are dropped. Quoted phrases and OR keep working.
_LEADING_DASHES = re.compile(r"(^|\s)-+")


def to_search_text(query: str) -> str:
    return _LEADING_DASHES.sub(r"\1", query).strip()


def search(db: Session, tenant: TenantContext, query: str, *, limit: int) -> list[ChunkHit]:
    """Top `limit` chunks of the caller's organization for `query`, best first."""
    search_text = to_search_text(query)
    if not search_text:
        return []
    rows = db.execute(
        _KEYWORD_SQL,
        {"query": search_text, "organization_id": tenant.organization_id, "limit": limit},
    )
    return [ChunkHit(**row._mapping) for row in rows]
