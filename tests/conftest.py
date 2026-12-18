"""Shared test fixtures.

Tests run against a real PostgreSQL + pgvector server (the Compose `db` service), never SQLite:
the composite foreign keys, generated tsvector columns and vector type only exist in Postgres.

* ``test_engine`` (once per session): recreates the ``<POSTGRES_DB>_test`` database and applies the
  real Alembic migration to it, so tests exercise exactly the schema production uses.
* ``db`` (per test): a session inside an outer transaction that is rolled back afterwards, so
  tests are isolated from each other without recreating the database. Code under test may call
  ``commit()``; with ``join_transaction_mode="create_savepoint"`` that only releases a savepoint.
"""

import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.auth.security import create_access_token, hash_password
from backend.config import Settings, get_settings
from backend.database.models import Chunk, Document, Organization, Role, User
from backend.database.session import get_db
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.tokens import BgeTokenCounter
from backend.main import create_app
from tests.fakes import FakeEmbeddings

TEST_PASSWORD = "correct horse battery staple"


def recreate_database(settings: Settings, name: str) -> URL:
    """Drop and create an empty database on the configured server; return its URL."""
    admin = create_engine(settings.database_url("postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    admin.dispose()
    return settings.database_url(name)


def drop_database(settings: Settings, name: str) -> None:
    admin = create_engine(settings.database_url("postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def alembic_config(url: URL) -> Config:
    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = url
    return cfg


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def test_engine(settings: Settings) -> Iterator[Engine]:
    url = recreate_database(settings, f"{settings.postgres_db}_test")
    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(test_engine: Engine) -> Iterator[Session]:
    connection = test_engine.connect()
    outer = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        outer.rollback()
        connection.close()


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as test_client:
        yield test_client


# ---------- factories ----------

MakeOrg = Callable[[str], Organization]
MakeUser = Callable[..., User]


@pytest.fixture
def make_org(db: Session) -> MakeOrg:
    def _make(slug: str) -> Organization:
        org = Organization(slug=slug, name=f"{slug} workspace")
        db.add(org)
        db.flush()
        return org

    return _make


@pytest.fixture
def make_user(db: Session) -> MakeUser:
    def _make(org: Organization, role: Role = Role.MEMBER, email: str | None = None) -> User:
        user = User(
            organization_id=org.id,
            email=email or f"{role.value}-{uuid.uuid4().hex[:8]}@{org.slug}.test",
            role=role.value,
            password_hash=hash_password(TEST_PASSWORD),
        )
        db.add(user)
        db.flush()
        return user

    return _make


@pytest.fixture
def make_document(db: Session) -> Callable[..., Document]:
    def _make(org: Organization, source_id: str | None = None, title: str = "Doc") -> Document:
        doc = Document(organization_id=org.id, source_id=source_id or uuid.uuid4().hex, title=title)
        db.add(doc)
        db.flush()
        return doc

    return _make


@pytest.fixture
def auth_header(settings: Settings) -> Callable[[User], dict[str, str]]:
    def _header(user: User) -> dict[str, str]:
        token = create_access_token(settings, user_id=user.id, organization_id=user.organization_id)
        return {"Authorization": f"Bearer {token}"}

    return _header


# ---------- M2: ingestion fixtures ----------


@pytest.fixture(scope="session")
def tokenizer_path(settings: Settings) -> Path:
    """bge tokenizer files only (small download, cached under data/models)."""
    return ensure_model_files(
        settings.model_dir, settings.embedding_model_revision, include_weights=False
    )


@pytest.fixture(scope="session")
def splitter(tokenizer_path: Path) -> TokenAwareSplitter:
    return TokenAwareSplitter(BgeTokenCounter(tokenizer_path))


@pytest.fixture
def committed_sessions(test_engine: Engine) -> Iterator[sessionmaker[Session]]:
    """Sessions that really COMMIT, for tests that need several connections (job queue, worker).

    Everything is truncated afterwards so the rollback-based tests still see an empty database.
    """
    yield sessionmaker(bind=test_engine, expire_on_commit=False)
    with test_engine.begin() as conn:
        conn.execute(text("TRUNCATE organizations, usage_counters CASCADE"))


# ---------- M3: retrieval fixtures ----------

MakeChunk = Callable[..., Chunk]


@pytest.fixture
def make_chunk(db: Session) -> MakeChunk:
    """Insert an indexed chunk; embedded with FakeEmbeddings unless an embedder is given."""
    counters: dict[uuid.UUID, int] = {}

    def _make(
        doc: Document,
        text: str,
        *,
        embedder: Embeddings | None = None,
        page: int | None = None,
        section: str | None = None,
    ) -> Chunk:
        index = counters.get(doc.id, 0)
        counters[doc.id] = index + 1
        chunk = Chunk(
            organization_id=doc.organization_id,
            document_id=doc.id,
            chunk_index=index,
            text=text,
            page=page,
            section=section,
            token_count=len(text.split()),
            embedding=(embedder or FakeEmbeddings()).embed_documents([text])[0],
        )
        db.add(chunk)
        db.flush()
        return chunk

    return _make
