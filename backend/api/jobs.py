"""GET /jobs/{id}: ingestion job status for the caller's own organization."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.api.schemas import JobOut
from backend.auth.deps import CurrentTenant
from backend.database.session import get_db
from backend.services.jobs import get_job

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobOut)
def read_job(
    job_id: uuid.UUID, tenant: CurrentTenant, db: Annotated[Session, Depends(get_db)]
) -> JobOut:
    job = get_job(db, tenant, job_id)
    if job is None:  # also for other tenants' jobs: 404, never 403, so IDs don't leak
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return JobOut.model_validate(job)
