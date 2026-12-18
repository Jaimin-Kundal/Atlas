"""Tenant-scoped ingestion job queries (CLAUDE.md: every function takes a TenantContext)."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import IngestionJob


def get_job(db: Session, tenant: TenantContext, job_id: uuid.UUID) -> IngestionJob | None:
    """Return the job only if it belongs to the caller's organization (else None -> 404)."""
    return db.scalars(
        select(IngestionJob).where(
            IngestionJob.id == job_id, IngestionJob.organization_id == tenant.organization_id
        )
    ).one_or_none()
