"""Ingestion worker: claims jobs and indexes documents.

    python -m backend.workers.ingest                  # run until stopped (SIGTERM / Ctrl-C)
    python -m backend.workers.ingest --until-empty    # process everything queued, then exit

Per job:
  1. claim (own transaction, committed: the lease becomes visible to other workers)
  2. read file, parse, split, embed (no database locks held; the slow part)
  3. write transaction: verify the claim is still ours, replace chunks, mark succeeded, commit
  On error: requeue (attempts left) or fail (none left), with the error message kept on the job.
"""

import argparse
import logging
import signal
import threading
import time
from types import FrameType

from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session, sessionmaker

from backend.config import Settings, get_settings
from backend.ingestion import jobs
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.parsing import DocumentParseError
from backend.ingestion.pipeline import IndexingError, load_document, prepare_chunks, replace_chunks
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.storage import ObjectStorage, make_storage
from backend.ingestion.tokens import BgeTokenCounter

log = logging.getLogger("atlas.worker")

# Errors that retrying cannot fix: fail the job immediately instead of burning attempts.
PERMANENT_ERRORS = (DocumentParseError, IndexingError)


class Worker:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        storage: ObjectStorage,
        embedder: Embeddings,
        splitter: TokenAwareSplitter,
        settings: Settings,
    ) -> None:
        self._sessions = sessions
        self._storage = storage
        self._embedder = embedder
        self._splitter = splitter
        self._settings = settings

    def run_once(self) -> bool:
        """Process at most one job. Returns False when the queue was empty."""
        with self._sessions() as db:
            recovered = jobs.fail_exhausted_leases(db)
            if recovered:
                log.warning("failed %d job(s) whose final attempt crashed", recovered)
            job = jobs.claim_next(db, lease_seconds=self._settings.job_lease_seconds)
        if job is None:
            return False

        started = time.perf_counter()
        try:
            chunks = self._process(job)
        except jobs.LeaseLostError:
            log.warning("job %s: lease lost; another worker owns it now", job.id)
        except PERMANENT_ERRORS as exc:
            self._fail(job, f"{type(exc).__name__}: {exc}", permanent=True)
        except Exception as exc:  # transient (I/O, DB, model): retry while attempts remain
            log.exception("job %s attempt %d failed", job.id, job.attempts)
            self._fail(job, f"{type(exc).__name__}: {exc}", permanent=False)
        else:
            log.info(
                "job %s: indexed document %s (%d chunks) in %.2fs",
                job.id,
                job.document_id,
                chunks,
                time.perf_counter() - started,
            )
        return True

    def _process(self, job: jobs.ClaimedJob) -> int:
        with self._sessions() as db:
            doc = load_document(db, job.organization_id, job.document_id)
            key = doc.storage_key or ""
        raw = self._storage.get(key)
        drafts, vectors = prepare_chunks(
            raw, key, self._splitter, self._embedder, dim=self._settings.embedding_dim
        )
        with self._sessions() as db, db.begin():
            jobs.lock_claim(db, job)  # raises LeaseLostError if the job was taken over
            doc = load_document(db, job.organization_id, job.document_id)
            if doc.storage_key != key:
                # A newer version was registered meanwhile and has its own job: drop this result.
                log.info("job %s superseded by a newer version of the document", job.id)
                jobs.mark_succeeded(db, job)
                return 0
            count = replace_chunks(db, doc, drafts, vectors)
            jobs.mark_succeeded(db, job)
        return count

    def _fail(self, job: jobs.ClaimedJob, error: str, *, permanent: bool) -> None:
        if permanent:  # skip the remaining attempts
            job = jobs.ClaimedJob(
                job.id, job.organization_id, job.document_id, job.attempts, job.attempts
            )
        with self._sessions() as db:
            final = jobs.record_failure(db, job, error)
        log.warning("job %s %s: %s", job.id, "FAILED" if final else "will retry", error)

    def run(self, stop: threading.Event, *, until_empty: bool = False) -> None:
        while not stop.is_set():
            if not self.run_once():
                if until_empty:
                    return
                stop.wait(self._settings.worker_poll_seconds)


def build_worker(settings: Settings) -> Worker:
    from backend.database.session import get_sessionmaker

    model_path = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    splitter = TokenAwareSplitter(
        BgeTokenCounter(model_path),
        chunk_tokens=settings.chunk_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        hard_max_tokens=settings.chunk_hard_max_tokens,
    )
    embedder = BgeEmbeddings(
        model_path, dim=settings.embedding_dim, batch_size=settings.embedding_batch_size
    )
    return Worker(get_sessionmaker(), make_storage(settings), embedder, splitter, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--until-empty", action="store_true", help="exit when the queue is empty")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    stop = threading.Event()

    def _stop(signum: int, _frame: FrameType | None) -> None:
        log.info("signal %d received; finishing the current job, then stopping", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    worker = build_worker(get_settings())
    started = time.perf_counter()
    worker.run(stop, until_empty=args.until_empty)
    log.info("worker stopped after %.1fs", time.perf_counter() - started)


if __name__ == "__main__":
    main()
