"""Two fully populated tenants for security tests (M5), really committed.

Each tenant has an admin, a read-only member, one canary document (stored file + chunk) and its
ingestion job. The canary text is unique per tenant, so any leak is obvious in a response or a
prompt. Use with the `committed_sessions` fixture, which truncates everything afterwards.
"""

import hashlib
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.api.deps import (
    get_query_embedder,
    get_query_graph,
    get_query_token_counter,
    get_storage,
)
from backend.auth.security import create_access_token, hash_password
from backend.config import Settings, get_settings
from backend.database.models import Chunk, Document, IngestionJob, Organization, Role, User
from backend.database.session import get_db
from backend.ingestion.storage import object_key
from backend.ingestion.tokens import BgeTokenCounter
from backend.main import create_app
from backend.rag.graph import build_query_graph
from backend.rag.nodes import GraphDeps
from tests.fakes import FakeEmbeddings, MemoryStorage, ScriptedChatModel

Sessions = sessionmaker[Session]


@dataclass(frozen=True)
class Tenant:
    name: str
    org_id: uuid.UUID
    admin: User
    member: User
    document_id: uuid.UUID
    job_id: uuid.UUID
    canary: str  # appears in this tenant's document only


@dataclass(frozen=True)
class World:
    a: Tenant
    b: Tenant
    storage: MemoryStorage
    chat: ScriptedChatModel


def _tenant(db: Session, storage: MemoryStorage, name: str) -> Tenant:
    canary = f"CANARY-{name.upper()}-{uuid.uuid4().hex[:8]} confidential roadmap"
    org = Organization(slug=f"{name}-{uuid.uuid4().hex[:6]}", name=f"tenant {name}")
    db.add(org)
    db.flush()
    users = {
        role: User(
            organization_id=org.id,
            email=f"{role.value}@{org.slug}.test",
            role=role.value,
            password_hash=hash_password("unused-password-123"),
        )
        for role in (Role.ADMIN, Role.MEMBER)
    }
    db.add_all(users.values())
    data = f"# Roadmap\n\n{canary}\n".encode()
    digest = hashlib.sha256(data).hexdigest()
    doc = Document(
        organization_id=org.id,
        source_id=f"{name}-roadmap",
        title=f"{name} roadmap",
        content_hash=digest,
        status="indexed",
    )
    db.add(doc)
    db.flush()
    doc.storage_key = object_key(org.id, doc.id, digest, ".md")
    storage.put(doc.storage_key, data, "text/markdown")
    db.add(
        Chunk(
            organization_id=org.id,
            document_id=doc.id,
            chunk_index=0,
            text=canary,
            section="Roadmap",
            token_count=5,
            embedding=FakeEmbeddings().embed_documents([canary])[0],
        )
    )
    job = IngestionJob(
        organization_id=org.id, document_id=doc.id, state="succeeded", attempts=1, max_attempts=3
    )
    db.add(job)
    db.flush()
    return Tenant(name, org.id, users[Role.ADMIN], users[Role.MEMBER], doc.id, job.id, canary)


def build_world(sessions: Sessions) -> World:
    storage = MemoryStorage()
    with sessions() as db:
        a, b = _tenant(db, storage, "a"), _tenant(db, storage, "b")
        db.commit()
    return World(a, b, storage, ScriptedChatModel())


def make_client(
    world: World,
    sessions: Sessions,
    tokenizer_path: Path,
    settings: Settings | None = None,
) -> Iterator[TestClient]:
    """App with real DB sessions, fake storage/embeddings/chat, optional settings override."""
    app = create_app()

    def db_session() -> Iterator[Session]:
        with sessions() as db:
            yield db

    graph = build_query_graph(GraphDeps(sessions, FakeEmbeddings(), world.chat, min_similarity=0.1))
    counter = BgeTokenCounter(tokenizer_path)
    app.dependency_overrides[get_db] = db_session
    app.dependency_overrides[get_storage] = lambda: world.storage
    app.dependency_overrides[get_query_graph] = lambda: graph
    app.dependency_overrides[get_query_embedder] = FakeEmbeddings
    app.dependency_overrides[get_query_token_counter] = lambda: counter
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        yield client


def bearer(settings: Settings, user: User) -> dict[str, str]:
    token = create_access_token(settings, user_id=user.id, organization_id=user.organization_id)
    return {"Authorization": f"Bearer {token}"}
