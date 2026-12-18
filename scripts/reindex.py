"""Queue a re-index of every stored document, e.g. after a chunking or embedding-model change.

    uv run python -m scripts.reindex --org ibm-demo      # one workspace
    uv run python -m scripts.reindex --all               # every workspace
    uv run python -m backend.workers.ingest --until-empty

Content is unchanged, so normal registration would deduplicate it; this enqueues jobs directly.
Documents that already have a queued or running job are skipped. Old chunks stay searchable until
each document's new chunks atomically replace them.
"""

import argparse

from sqlalchemy import exists, select

from backend.config import get_settings
from backend.database.models import Document, IngestionJob, JobState, Organization
from backend.database.session import get_sessionmaker
from backend.ingestion.jobs import enqueue


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue re-indexing of stored documents")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--org", help="organization slug")
    scope.add_argument("--all", action="store_true", help="all organizations")
    args = parser.parse_args()

    active_job = exists().where(
        IngestionJob.document_id == Document.id,
        IngestionJob.state.in_([JobState.QUEUED.value, JobState.RUNNING.value]),
    )
    stmt = select(Document).where(Document.storage_key.is_not(None), ~active_job)
    if args.org:
        stmt = stmt.join(Organization, Organization.id == Document.organization_id).where(
            Organization.slug == args.org
        )

    max_attempts = get_settings().job_max_attempts
    with get_sessionmaker()() as db:
        docs = db.scalars(stmt).all()
        for doc in docs:
            enqueue(
                db,
                organization_id=doc.organization_id,
                document_id=doc.id,
                max_attempts=max_attempts,
            )
        db.commit()
    print(f"queued {len(docs)} document(s) for re-indexing")


if __name__ == "__main__":
    main()
