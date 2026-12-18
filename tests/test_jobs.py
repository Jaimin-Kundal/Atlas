"""Job queue semantics: SKIP LOCKED claiming, leases, retries, fencing (real commits)."""

import uuid

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import Document, IngestionJob, Organization
from backend.ingestion import jobs

Sessions = sessionmaker[Session]


def setup_jobs(sessions: Sessions, count: int, max_attempts: int = 3) -> list[uuid.UUID]:
    with sessions() as db:
        org = Organization(slug=f"org-{uuid.uuid4().hex[:6]}", name="org")
        db.add(org)
        db.flush()
        ids = []
        for i in range(count):
            doc = Document(organization_id=org.id, source_id=f"s{i}", title=f"d{i}")
            db.add(doc)
            db.flush()
            job = jobs.enqueue(
                db, organization_id=org.id, document_id=doc.id, max_attempts=max_attempts
            )
            ids.append(job.id)
        db.commit()
        return ids


def expire_lease(sessions: Sessions, job_id: uuid.UUID) -> None:
    with sessions() as db:
        db.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
        db.commit()


def job_row(sessions: Sessions, job_id: uuid.UUID) -> IngestionJob:
    with sessions() as db:
        return db.get_one(IngestionJob, job_id)


def test_claims_oldest_first_and_sets_a_lease(committed_sessions: Sessions) -> None:
    (first,) = setup_jobs(committed_sessions, 1)  # separate transactions: distinct created_at
    setup_jobs(committed_sessions, 1)
    with committed_sessions() as db:
        claimed = jobs.claim_next(db, lease_seconds=60)
    assert claimed is not None
    assert (claimed.id, claimed.attempts) == (first, 1)
    row = job_row(committed_sessions, first)
    assert row.state == "running"
    assert row.lease_expires_at is not None


def test_skip_locked_gives_concurrent_workers_different_jobs(committed_sessions: Sessions) -> None:
    first, second = setup_jobs(committed_sessions, 2)
    with committed_sessions() as worker_a, committed_sessions() as worker_b:
        # Worker A holds a lock on the first job (mid-claim, not yet committed) ...
        worker_a.execute(select(IngestionJob).where(IngestionJob.id == first).with_for_update())
        # ... worker B neither waits nor takes the same job: it skips to the next one.
        claimed = jobs.claim_next(worker_b, lease_seconds=60)
        worker_a.rollback()
    assert claimed is not None
    assert claimed.id == second


def test_empty_queue_returns_none(committed_sessions: Sessions) -> None:
    with committed_sessions() as db:
        assert jobs.claim_next(db, lease_seconds=60) is None


def test_running_job_with_live_lease_is_not_reclaimed(committed_sessions: Sessions) -> None:
    setup_jobs(committed_sessions, 1)
    with committed_sessions() as db:
        assert jobs.claim_next(db, lease_seconds=60) is not None
        assert jobs.claim_next(db, lease_seconds=60) is None


def test_expired_lease_is_reclaimed_with_next_attempt(committed_sessions: Sessions) -> None:
    (job_id,) = setup_jobs(committed_sessions, 1)
    with committed_sessions() as db:
        jobs.claim_next(db, lease_seconds=60)  # worker 1 claims, then "crashes"
    expire_lease(committed_sessions, job_id)
    with committed_sessions() as db:
        again = jobs.claim_next(db, lease_seconds=60)  # worker 2 recovers it
    assert again is not None
    assert (again.id, again.attempts) == (job_id, 2)


def test_stale_worker_cannot_commit_after_takeover(committed_sessions: Sessions) -> None:
    (job_id,) = setup_jobs(committed_sessions, 1)
    with committed_sessions() as db:
        stale = jobs.claim_next(db, lease_seconds=60)
    assert stale is not None
    expire_lease(committed_sessions, job_id)
    with committed_sessions() as db:
        fresh = jobs.claim_next(db, lease_seconds=60)
    assert fresh is not None
    with committed_sessions() as db, pytest.raises(jobs.LeaseLostError):
        jobs.lock_claim(db, stale)  # fencing: attempt 1 is no longer the owner
    with committed_sessions() as db:
        jobs.lock_claim(db, fresh)  # attempt 2 still owns it


def test_failures_retry_then_fail_permanently(committed_sessions: Sessions) -> None:
    (job_id,) = setup_jobs(committed_sessions, 1, max_attempts=2)
    for expected_final in (False, True):
        with committed_sessions() as db:
            claimed = jobs.claim_next(db, lease_seconds=60)
            assert claimed is not None
            assert jobs.record_failure(db, claimed, "boom") is expected_final
    row = job_row(committed_sessions, job_id)
    assert (row.state, row.attempts, row.last_error) == ("failed", 2, "boom")
    with committed_sessions() as db:
        doc = db.get_one(Document, row.document_id)
        assert doc.status == "failed"
        assert jobs.claim_next(db, lease_seconds=60) is None  # never retried again


def test_crash_on_final_attempt_marks_job_failed(committed_sessions: Sessions) -> None:
    (job_id,) = setup_jobs(committed_sessions, 1, max_attempts=1)
    with committed_sessions() as db:
        jobs.claim_next(db, lease_seconds=60)  # the only attempt; the worker then dies
    expire_lease(committed_sessions, job_id)
    with committed_sessions() as db:
        assert jobs.fail_exhausted_leases(db) == 1
    row = job_row(committed_sessions, job_id)
    assert row.state == "failed"
    assert "lease expired" in (row.last_error or "")
