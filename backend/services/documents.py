"""Tenant-scoped document queries.

Rule (CLAUDE.md): every function here takes a required TenantContext and filters by
organization_id in SQL. There are deliberately no unscoped helpers such as "get document by id".
"""

import uuid
from collections.abc import Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import Chunk, Document, IngestionJob


def list_documents(
    db: Session, tenant: TenantContext, *, limit: int = 100, offset: int = 0
) -> Sequence[Document]:
    stmt = (
        select(Document)
        .where(Document.organization_id == tenant.organization_id)
        .order_by(Document.created_at.desc(), Document.id)  # id breaks ties deterministically
        .limit(limit)
        .offset(offset)
    )
    return db.scalars(stmt).all()


def get_document(db: Session, tenant: TenantContext, document_id: uuid.UUID) -> Document | None:
    """The caller's own document, or None (also for other tenants' IDs: callers answer 404)."""
    return db.scalars(
        select(Document).where(
            Document.organization_id == tenant.organization_id, Document.id == document_id
        )
    ).one_or_none()


def document_details(
    db: Session, tenant: TenantContext, document: Document
) -> tuple[int, IngestionJob | None]:
    """Chunk count and latest ingestion job of a document already loaded with get_document."""
    org = tenant.organization_id
    chunk_count = db.scalar(
        select(func.count())
        .select_from(Chunk)
        .where(Chunk.organization_id == org, Chunk.document_id == document.id)
    )
    latest_job = db.scalars(
        select(IngestionJob)
        .where(IngestionJob.organization_id == org, IngestionJob.document_id == document.id)
        .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
        .limit(1)
    ).one_or_none()
    return chunk_count or 0, latest_job


def delete_document(db: Session, tenant: TenantContext, document_id: uuid.UUID) -> bool:
    """Delete the caller's document; its chunks and jobs go with it (ON DELETE CASCADE).

    The caller commits, then removes the stored files. Returns False if there was nothing to
    delete in the caller's organization.
    """
    result = db.execute(
        delete(Document).where(
            Document.organization_id == tenant.organization_id, Document.id == document_id
        )
    )
    return bool(result.rowcount)  # type: ignore[attr-defined]


def indexed_source_ids(db: Session, tenant: TenantContext, source_ids: Sequence[str]) -> set[str]:
    """Which of these source IDs exist in the caller's organization AND have chunks (are
    searchable). Used by the benchmark's gold-coverage check."""
    if not source_ids:
        return set()
    rows = db.scalars(
        select(Document.source_id)
        .where(
            Document.organization_id == tenant.organization_id,
            Document.source_id.in_(list(source_ids)),
        )
        .where(
            select(Chunk.id)
            .where(
                Chunk.organization_id == Document.organization_id, Chunk.document_id == Document.id
            )
            .exists()
        )
    )
    return set(rows)
