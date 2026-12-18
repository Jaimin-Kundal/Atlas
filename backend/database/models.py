"""SQLAlchemy ORM models.

Tenant isolation is enforced by the schema itself, not only by application code:

* every tenant-owned row carries ``organization_id``;
* ``chunks`` and ``ingestion_jobs`` reference ``documents`` through a *composite* foreign key
  ``(organization_id, document_id) -> documents(organization_id, id)``, so a chunk or job can never
  point at a document belonging to a different organization;
* ``documents(organization_id, source_id)`` is unique: the same source can exist once per tenant.

Status-like columns are plain text guarded by CHECK constraints (simpler to migrate than native
Postgres ENUM types). The migration in ``migrations/versions`` is hand-written and must stay in
sync with these models; ``tests/test_migrations.py`` checks that.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Must equal Settings.embedding_dim (ADR-002); changing it needs a migration and a full reindex.
EMBEDDING_DIM = 384


class Role(StrEnum):
    ADMIN = "admin"
    MEMBER = "member"  # read-only


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _check_in(column: str, enum: type[StrEnum]) -> str:
    values = ", ".join(f"'{member.value}'" for member in enum)
    return f"{column} IN ({values})"


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Organization(TimestampMixin, Base):
    __tablename__ = "organizations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)

    users: Mapped[list["User"]] = relationship(back_populates="organization")


class User(TimestampMixin, Base):
    """One organization per user (ADR-005)."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(_check_in("role", Role), name="ck_users_role"),
        CheckConstraint("email = lower(email)", name="ck_users_email_lowercase"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    email: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, default=Role.MEMBER.value)

    organization: Mapped[Organization] = relationship(back_populates="users")


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("organization_id", "source_id", name="uq_documents_org_source"),
        # Target of the composite foreign keys from chunks and ingestion_jobs.
        UniqueConstraint("organization_id", "id", name="uq_documents_org_id"),
        CheckConstraint(_check_in("status", DocumentStatus), name="ck_documents_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False
    )
    source_id: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str | None] = mapped_column(Text)  # S3 key in prod, local path in dev
    content_hash: Mapped[str | None] = mapped_column(Text)  # sha256 hex of the source content
    status: Mapped[str] = mapped_column(Text, nullable=False, default=DocumentStatus.PENDING.value)
    # Provenance: dataset name/revision, snapshot date, license, ... (MVP_PLAN section 2).
    source_metadata: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default="{}"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class Chunk(TimestampMixin, Base):
    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "document_id"],
            ["documents.organization_id", "documents.id"],
            name="fk_chunks_document_same_org",
            ondelete="CASCADE",
        ),
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        Index("ix_chunks_org_document", "organization_id", "document_id"),
        Index("ix_chunks_fts_english", "fts_english", postgresql_using="gin"),
        Index("ix_chunks_fts_simple", "fts_simple", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    # Generated by Postgres from `text`; never written by the application (ADR-007).
    fts_english: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english'::regconfig, text)", persisted=True)
    )
    fts_simple: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple'::regconfig, text)", persisted=True)
    )


class IngestionJob(TimestampMixin, Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "document_id"],
            ["documents.organization_id", "documents.id"],
            name="fk_jobs_document_same_org",
            ondelete="CASCADE",
        ),
        CheckConstraint(_check_in("state", JobState), name="ck_jobs_state"),
        CheckConstraint("attempts >= 0 AND attempts <= max_attempts", name="ck_jobs_attempts"),
        # Supports the worker's claim query: WHERE state = ... ORDER BY created_at.
        Index("ix_jobs_state_lease", "state", "lease_expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, default=JobState.QUEUED.value)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class UsageCounter(Base):
    """Fixed-window request counters for quotas (M5, ADR-020).

    Not tenant content: `scope` names what is counted, e.g. "search:user:<uuid>" or
    "search:global". One row per scope per window; the quota code increments it atomically.
    """

    __tablename__ = "usage_counters"
    __table_args__ = (
        CheckConstraint("count >= 0", name="ck_usage_counters_count"),
        Index("ix_usage_counters_window_start", "window_start"),  # for deleting old windows
    )

    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, nullable=False)
