"""Register a source file for indexing (used by both the upload API and the dataset importer).

Deduplication is by (organization_id, source_id) + content hash:
* new source                   -> create document, store file, enqueue job
* same source, same content    -> nothing to do (no duplicate document, chunks or job)
* same source, changed content -> store the new file, enqueue a re-index job; the old chunks stay
                                  searchable until the new ones atomically replace them
* same source, same content, but its last indexing FAILED -> enqueue a retry

The caller commits. The file is written to storage before the database commit; if the commit then
fails, an orphaned object is left behind (harmless, and cleaned up by the delete flow in M5).
"""

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import Document, DocumentStatus, IngestionJob
from backend.ingestion.jobs import enqueue
from backend.ingestion.storage import ObjectStorage, object_key

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
}


@dataclass(frozen=True)
class Registration:
    document: Document
    job: IngestionJob | None  # None when the content was already indexed or queued

    @property
    def deduplicated(self) -> bool:
        return self.job is None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def register_source(
    db: Session,
    storage: ObjectStorage,
    *,
    organization_id: uuid.UUID,
    source_id: str,
    title: str,
    data: bytes,
    ext: str,
    max_attempts: int,
    source_url: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Registration:
    content_hash = sha256_hex(data)
    doc = db.scalars(
        select(Document)
        .where(Document.organization_id == organization_id, Document.source_id == source_id)
        .with_for_update()  # serialize concurrent registrations of the same source
    ).one_or_none()

    if (
        doc is not None
        and doc.content_hash == content_hash
        and doc.status != DocumentStatus.FAILED.value
    ):
        # Unchanged content: nothing to re-index. Display fields can still be corrected (e.g. a
        # fixed title); chunks don't contain them, so this needs no job.
        doc.title = title
        doc.source_url = source_url
        return Registration(doc, None)
    if doc is None:
        doc = Document(organization_id=organization_id, source_id=source_id, title=title)
        db.add(doc)
        db.flush()  # assigns doc.id, needed for the storage key

    key = object_key(organization_id, doc.id, content_hash, ext)
    storage.put(key, data, CONTENT_TYPES.get(ext, "application/octet-stream"))

    doc.title = title
    doc.source_url = source_url
    doc.storage_key = key
    doc.content_hash = content_hash
    doc.source_metadata = metadata or {}
    if doc.status != DocumentStatus.INDEXED.value:
        doc.status = DocumentStatus.PENDING.value  # an indexed doc stays searchable meanwhile
    job = enqueue(
        db, organization_id=organization_id, document_id=doc.id, max_attempts=max_attempts
    )
    return Registration(doc, job)
