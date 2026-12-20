"""Tenant-scoped workspace overview (M7): who the workspace is, how big it is, where it came from.

Same rule as every other service (CLAUDE.md): each function takes a required TenantContext and
filters by organization_id in SQL.
"""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import Chunk, Document, Organization


@dataclass(frozen=True)
class Corpus:
    """Documents imported from one dataset revision (source_metadata written by import_datasets)."""

    dataset: str
    revision: str | None
    license: str | None
    documents: int
    first_imported_at: str | None  # ISO-8601 strings exactly as stored at import time
    last_imported_at: str | None


@dataclass(frozen=True)
class Overview:
    organization: Organization
    status_counts: dict[str, int]
    chunks: int
    corpora: list[Corpus]


def get_organization(db: Session, tenant: TenantContext) -> Organization:
    """The caller's own organization (it exists: the token check just loaded its user)."""
    return db.scalars(select(Organization).where(Organization.id == tenant.organization_id)).one()


def workspace_overview(db: Session, tenant: TenantContext) -> Overview:
    org_id = tenant.organization_id
    organization = get_organization(db, tenant)

    status_rows = db.execute(
        select(Document.status, func.count())
        .where(Document.organization_id == org_id)
        .group_by(Document.status)
    ).all()

    chunks = db.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.organization_id == org_id)
    )

    meta = Document.source_metadata
    dataset = meta["dataset"].astext
    revision = meta["revision"].astext
    license_ = meta["license"].astext
    imported_at = meta["imported_at"].astext  # ISO strings in one format: text order = time order
    corpus_rows = db.execute(
        select(
            dataset, revision, license_, func.count(), func.min(imported_at), func.max(imported_at)
        )
        .where(Document.organization_id == org_id, dataset.is_not(None))
        .group_by(dataset, revision, license_)
        .order_by(dataset, revision)
    ).all()

    return Overview(
        organization=organization,
        status_counts={status: count for status, count in status_rows},
        chunks=chunks or 0,
        corpora=[Corpus(*row) for row in corpus_rows],
    )
