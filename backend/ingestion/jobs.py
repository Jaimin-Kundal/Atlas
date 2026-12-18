"""PostgreSQL-backed job queue with expiring leases (MVP_PLAN section 4).

Lifecycle:  queued --claim--> running --success--> succeeded
                                  |--error, attempts left--> queued (retried)
                                  |--error, no attempts left--> failed
                                  '--lease expires (worker died)--> claimable again, or failed
                                     once attempts are used up

* Claiming uses FOR UPDATE SKIP LOCKED: concurrent workers never get the same job and never block
  each other.
* A lease (lease_expires_at) makes crashed work recoverable: a "running" job whose lease is in the
  past can be claimed again.
* `attempts` doubles as a fencing token. Every later write for a claim checks that attempts still
  equals the value seen at claim time, so a worker whose lease expired (and whose job was
  reclaimed by another worker) cannot overwrite the newer worker's results.

The worker is a system actor: the organization comes from the job row, never from user input.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from backend.database.models import Document, DocumentStatus, IngestionJob, JobState

MAX_ERROR_CHARS = 2000


@dataclass(frozen=True)
class ClaimedJob:
    id: uuid.UUID
    organization_id: uuid.UUID
    document_id: uuid.UUID
    attempts: int  # fencing token
    max_attempts: int


class LeaseLostError(Exception):
    """This claim is no longer valid: the lease expired and the job was taken over."""


def enqueue(
    db: Session, *, organization_id: uuid.UUID, document_id: uuid.UUID, max_attempts: int
) -> IngestionJob:
    job = IngestionJob(
        organization_id=organization_id,
        document_id=document_id,
        state=JobState.QUEUED.value,
        max_attempts=max_attempts,
    )
    db.add(job)
    db.flush()
    return job


_CLAIM_SQL = text(
    """
    WITH next AS (
        SELECT id FROM ingestion_jobs
        WHERE attempts < max_attempts
          AND (state = 'queued' OR (state = 'running' AND lease_expires_at < now()))
        ORDER BY created_at, id
        LIMIT 1
        FOR UPDATE SKIP LOCKED
    )
    UPDATE ingestion_jobs AS j
    SET state = 'running',
        attempts = j.attempts + 1,
        lease_expires_at = now() + make_interval(secs => :lease_seconds),
        updated_at = now()
    FROM next
    WHERE j.id = next.id
    RETURNING j.id, j.organization_id, j.document_id, j.attempts, j.max_attempts
    """
)


def claim_next(db: Session, *, lease_seconds: int) -> ClaimedJob | None:
    """Claim the oldest available job and commit, so the lease is visible to other workers.

    "Oldest" means by created_at, which Postgres sets to the *transaction* start time: jobs
    enqueued in different transactions are claimed in order; jobs enqueued together in one
    transaction (e.g. a dataset import) are claimed in arbitrary order among themselves.
    """
    row = db.execute(_CLAIM_SQL, {"lease_seconds": lease_seconds}).one_or_none()
    if row is None:
        db.commit()
        return None
    job = ClaimedJob(*row)
    # An already indexed document keeps "indexed" while it is re-indexed: its previous chunks
    # stay searchable until the new ones replace them atomically (ADR-013).
    db.execute(
        update(Document)
        .where(
            Document.organization_id == job.organization_id,
            Document.id == job.document_id,
            Document.status != DocumentStatus.INDEXED.value,
        )
        .values(status=DocumentStatus.PROCESSING.value)
    )
    db.commit()
    return job


def lock_claim(db: Session, job: ClaimedJob) -> None:
    """Lock the job row and verify the claim is still ours; raise LeaseLostError otherwise.

    Called at the start of the transaction that writes results, so two workers can never commit
    results for the same job.
    """
    still_ours = db.scalars(
        select(IngestionJob.id)
        .where(
            IngestionJob.id == job.id,
            IngestionJob.state == JobState.RUNNING.value,
            IngestionJob.attempts == job.attempts,
        )
        .with_for_update()
    ).one_or_none()
    if still_ours is None:
        raise LeaseLostError(f"job {job.id} attempt {job.attempts} lost its lease")


def mark_succeeded(db: Session, job: ClaimedJob) -> None:
    """Call inside the same transaction as the result writes, after lock_claim()."""
    db.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job.id, IngestionJob.attempts == job.attempts)
        .values(state=JobState.SUCCEEDED.value, lease_expires_at=None, last_error=None)
    )


def record_failure(db: Session, job: ClaimedJob, error: str) -> bool:
    """Requeue the job, or fail it if no attempts remain. Returns True if it is now final."""
    final = job.attempts >= job.max_attempts
    result = db.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job.id,
            IngestionJob.attempts == job.attempts,
            IngestionJob.state == JobState.RUNNING.value,
        )
        .values(
            state=JobState.FAILED.value if final else JobState.QUEUED.value,
            lease_expires_at=None,
            last_error=error[:MAX_ERROR_CHARS],
        )
    )
    if result.rowcount and final:  # type: ignore[attr-defined]
        _set_document_status(db, job.organization_id, job.document_id, DocumentStatus.FAILED)
    db.commit()
    return final


def fail_exhausted_leases(db: Session) -> int:
    """Fail jobs whose last allowed attempt crashed (lease expired, no attempts left)."""
    rows = db.execute(
        text(
            """
            UPDATE ingestion_jobs
            SET state = 'failed', lease_expires_at = NULL, updated_at = now(),
                last_error = 'lease expired after the final attempt (worker crashed or timed out)'
            WHERE state = 'running' AND lease_expires_at < now() AND attempts >= max_attempts
            RETURNING organization_id, document_id
            """
        )
    ).all()
    for organization_id, document_id in rows:
        _set_document_status(db, organization_id, document_id, DocumentStatus.FAILED)
    db.commit()
    return len(rows)


def _set_document_status(
    db: Session, organization_id: uuid.UUID, document_id: uuid.UUID, status: DocumentStatus
) -> None:
    db.execute(
        update(Document)
        .where(Document.organization_id == organization_id, Document.id == document_id)
        .values(status=status.value)
    )
