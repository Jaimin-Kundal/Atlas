"""Index one document: storage -> parse -> split -> embed -> atomically replace its chunks.

The slow part (embedding) runs before any row is locked. The write phase (delete old chunks,
insert new ones, mark the document indexed) is one transaction: if anything fails, the previous
chunks stay searchable and nothing half-written is ever visible.
"""

import uuid
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.database.models import Chunk, Document, DocumentStatus
from backend.ingestion.parsing import parse
from backend.ingestion.splitting import ChunkDraft, TokenAwareSplitter


class IndexingError(Exception):
    """The document cannot be indexed (no text, bad vectors, ...); retrying will not help."""


def load_document(db: Session, organization_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    doc = db.scalars(
        select(Document).where(
            Document.organization_id == organization_id, Document.id == document_id
        )
    ).one_or_none()
    if doc is None:
        raise IndexingError(f"document {document_id} not found in organization")
    if not doc.storage_key:
        raise IndexingError(f"document {document_id} has no stored file")
    return doc


def prepare_chunks(
    raw: bytes,
    filename: str,
    splitter: TokenAwareSplitter,
    embedder: Embeddings,
    *,
    dim: int,
) -> tuple[list[ChunkDraft], list[list[float]]]:
    drafts = splitter.split(parse(raw, filename))
    if not drafts:
        raise IndexingError("document has no extractable text")
    vectors = embedder.embed_documents([d.text for d in drafts])
    if len(vectors) != len(drafts) or any(len(v) != dim for v in vectors):
        raise IndexingError("embedding model returned an unexpected number or size of vectors")
    return drafts, vectors


def replace_chunks(
    db: Session,
    doc: Document,
    drafts: Sequence[ChunkDraft],
    vectors: Sequence[Sequence[float]],
) -> int:
    """Swap the document's chunks for the new set. Caller owns the transaction (commit/rollback)."""
    db.execute(
        delete(Chunk).where(
            Chunk.organization_id == doc.organization_id, Chunk.document_id == doc.id
        )
    )
    db.add_all(
        Chunk(
            organization_id=doc.organization_id,
            document_id=doc.id,
            chunk_index=i,
            text=d.text,
            page=d.page,
            section=d.section,
            token_count=d.token_count,
            embedding=list(v),
        )
        for i, (d, v) in enumerate(zip(drafts, vectors, strict=True))
    )
    doc.status = DocumentStatus.INDEXED.value
    db.flush()
    return len(drafts)
