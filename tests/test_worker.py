"""End-to-end ingestion: register -> worker -> chunks (real DB commits, fake embeddings).

Includes the M2 acceptance test that KILLS a real worker process mid-job and shows the job is
recovered by another worker after the lease expires.
"""

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.config import Settings
from backend.database.models import Chunk, Document, IngestionJob, Organization
from backend.ingestion import jobs
from backend.ingestion.registration import Registration, register_source
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.storage import LocalStorage, ObjectStorage
from backend.workers.ingest import Worker
from tests.fakes import FailingEmbeddings, FakeEmbeddings, MemoryStorage
from tests.test_parsing import make_pdf

Sessions = sessionmaker[Session]
LONG_TEXT = " ".join(f"Paragraph {i} describes deployment spaces." for i in range(400))


@pytest.fixture
def org_id(committed_sessions: Sessions) -> uuid.UUID:
    with committed_sessions() as db:
        org = Organization(slug=f"org-{uuid.uuid4().hex[:6]}", name="org")
        db.add(org)
        db.commit()
        return org.id


def register(
    sessions: Sessions,
    storage: ObjectStorage,
    org_id: uuid.UUID,
    data: bytes,
    *,
    source_id: str = "doc-1",
    ext: str = ".txt",
    max_attempts: int = 3,
) -> Registration:
    with sessions() as db:
        reg = register_source(
            db,
            storage,
            organization_id=org_id,
            source_id=source_id,
            title=source_id,
            data=data,
            ext=ext,
            max_attempts=max_attempts,
        )
        db.commit()
        return reg


def make_worker(
    sessions: Sessions,
    storage: ObjectStorage,
    splitter: TokenAwareSplitter,
    settings: Settings,
    embedder: Embeddings | None = None,
) -> Worker:
    return Worker(sessions, storage, embedder or FakeEmbeddings(), splitter, settings)


def drain(worker: Worker) -> int:
    processed = 0
    while worker.run_once():
        processed += 1
    return processed


def chunks_of(sessions: Sessions, document_id: uuid.UUID) -> list[Chunk]:
    with sessions() as db:
        return list(
            db.scalars(
                select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
            )
        )


def job_state(sessions: Sessions, job_id: uuid.UUID) -> tuple[str, int, str | None]:
    with sessions() as db:
        job = db.get_one(IngestionJob, job_id)
        return job.state, job.attempts, job.last_error


def test_document_is_indexed_end_to_end(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    reg = register(committed_sessions, storage, org_id, LONG_TEXT.encode())
    assert reg.job is not None

    assert drain(make_worker(committed_sessions, storage, splitter, settings)) == 1

    chunks = chunks_of(committed_sessions, reg.document.id)
    assert len(chunks) > 1
    assert all(c.token_count <= 510 and len(c.embedding) == 384 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert job_state(committed_sessions, reg.job.id) == ("succeeded", 1, None)
    with committed_sessions() as db:
        assert db.get_one(Document, reg.document.id).status == "indexed"


def test_reimporting_identical_content_creates_nothing(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    first = register(committed_sessions, storage, org_id, LONG_TEXT.encode())
    drain(make_worker(committed_sessions, storage, splitter, settings))
    before = len(chunks_of(committed_sessions, first.document.id))

    again = register(committed_sessions, storage, org_id, LONG_TEXT.encode())

    assert again.deduplicated
    with committed_sessions() as db:
        assert db.scalar(select(func.count()).select_from(Document)) == 1
        assert db.scalar(select(func.count()).select_from(IngestionJob)) == 1
        assert db.scalar(select(func.count()).select_from(Chunk)) == before


def test_reimport_with_a_corrected_title_updates_it_without_reindexing(
    committed_sessions: Sessions, org_id: uuid.UUID
) -> None:
    """Found in M6: the IBM title fix didn't reach documents whose content was unchanged."""
    storage = MemoryStorage()
    first = register(committed_sessions, storage, org_id, b"Same text.", source_id="doc-t")
    with committed_sessions() as db:
        reg = register_source(
            db,
            storage,
            organization_id=org_id,
            source_id="doc-t",
            title="Corrected title",
            data=b"Same text.",
            ext=".txt",
            max_attempts=3,
            source_url="https://example.test/t",
        )
        db.commit()
    assert reg.deduplicated  # no new job: the content is the same
    with committed_sessions() as db:
        doc = db.get_one(Document, first.document.id)
        assert (doc.title, doc.source_url) == ("Corrected title", "https://example.test/t")
        assert db.scalar(select(func.count()).select_from(IngestionJob)) == 1


def test_changed_content_replaces_chunks_atomically(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    first = register(committed_sessions, storage, org_id, b"Version one text.")
    drain(make_worker(committed_sessions, storage, splitter, settings))

    # A re-index whose embedding fails must leave the old chunks searchable.
    register(committed_sessions, storage, org_id, b"Version two text.", max_attempts=1)
    failing = make_worker(committed_sessions, storage, splitter, settings, FailingEmbeddings())
    drain(failing)
    assert [c.text for c in chunks_of(committed_sessions, first.document.id)] == [
        "Version one text."
    ]

    # A successful re-index swaps them.
    register(committed_sessions, storage, org_id, b"Version three text.")
    drain(make_worker(committed_sessions, storage, splitter, settings))
    assert [c.text for c in chunks_of(committed_sessions, first.document.id)] == [
        "Version three text."
    ]


def test_indexed_document_stays_indexed_while_reindexed(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    """Its old chunks stay searchable during a re-index, so its status must say so too."""
    storage = MemoryStorage()
    first = register(committed_sessions, storage, org_id, b"Version one text.")
    drain(make_worker(committed_sessions, storage, splitter, settings))

    def status() -> str:
        with committed_sessions() as db:
            return db.get_one(Document, first.document.id).status

    register(committed_sessions, storage, org_id, b"Version two text.", max_attempts=2)
    with committed_sessions() as db:
        claimed = jobs.claim_next(db, lease_seconds=60)
    assert claimed is not None
    assert status() == "indexed"  # claimed, not finished

    with committed_sessions() as db:
        jobs.record_failure(db, claimed, "RuntimeError: transient")  # requeued, 1 attempt left
    assert status() == "indexed"

    drain(make_worker(committed_sessions, storage, splitter, settings))
    assert status() == "indexed"
    assert [c.text for c in chunks_of(committed_sessions, first.document.id)] == [
        "Version two text."
    ]


def test_new_document_is_processing_while_claimed(
    committed_sessions: Sessions, org_id: uuid.UUID
) -> None:
    reg = register(committed_sessions, MemoryStorage(), org_id, b"Fresh text.")
    with committed_sessions() as db:
        assert jobs.claim_next(db, lease_seconds=60) is not None
    with committed_sessions() as db:
        assert db.get_one(Document, reg.document.id).status == "processing"


def test_failing_embedder_fails_job_after_max_attempts(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    reg = register(committed_sessions, storage, org_id, b"Some text.", max_attempts=3)
    embedder = FailingEmbeddings()

    assert drain(make_worker(committed_sessions, storage, splitter, settings, embedder)) == 3

    assert reg.job is not None
    state, attempts, error = job_state(committed_sessions, reg.job.id)
    assert (state, attempts) == ("failed", 3)
    assert error == "RuntimeError: embedding backend unavailable"
    assert embedder.calls == 3
    with committed_sessions() as db:
        assert db.get_one(Document, reg.document.id).status == "failed"


def test_unparseable_file_fails_immediately_without_retries(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    reg = register(committed_sessions, storage, org_id, b"%PDF-1.7 garbage", ext=".pdf")
    assert drain(make_worker(committed_sessions, storage, splitter, settings)) == 1
    assert reg.job is not None
    state, attempts, error = job_state(committed_sessions, reg.job.id)
    assert (state, attempts) == ("failed", 1)
    assert error is not None and error.startswith("DocumentParseError")


def test_pdf_chunks_keep_page_numbers(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    storage = MemoryStorage()
    pdf = make_pdf(["Installation guide page.", "Configuration guide page."])
    reg = register(committed_sessions, storage, org_id, pdf, ext=".pdf")
    drain(make_worker(committed_sessions, storage, splitter, settings))
    assert [(c.page, c.text) for c in chunks_of(committed_sessions, reg.document.id)] == [
        (1, "Installation guide page."),
        (2, "Configuration guide page."),
    ]


def test_killed_worker_job_is_recovered_after_lease_expiry(
    committed_sessions: Sessions,
    org_id: uuid.UUID,
    splitter: TokenAwareSplitter,
    settings: Settings,
    tmp_path: Path,
) -> None:
    storage = LocalStorage(tmp_path / "storage")
    reg = register(committed_sessions, storage, org_id, b"Text that will survive a crash.")
    assert reg.job is not None
    marker = tmp_path / "started"

    env = {
        **os.environ,
        "POSTGRES_DB": f"{settings.postgres_db}_test",
        "JOB_LEASE_SECONDS": "2",
    }
    proc = subprocess.Popen(  # noqa: S603 (fixed argv, test-only)
        [
            sys.executable,
            "-m",
            "tests.helpers.crashing_worker",
            str(tmp_path / "storage"),
            str(marker),
        ],
        env=env,
    )
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            assert proc.poll() is None, "crashing worker exited early"
            assert time.monotonic() < deadline, "worker never started embedding"
            time.sleep(0.1)
        proc.kill()  # SIGKILL: no cleanup, exactly like a crash or an OOM kill
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert job_state(committed_sessions, reg.job.id)[:2] == ("running", 1)  # orphaned
    time.sleep(2.5)  # let the 2-second lease expire

    assert drain(make_worker(committed_sessions, storage, splitter, settings)) == 1
    assert job_state(committed_sessions, reg.job.id) == ("succeeded", 2, None)
    assert [c.text for c in chunks_of(committed_sessions, reg.document.id)] == [
        "Text that will survive a crash."
    ]
