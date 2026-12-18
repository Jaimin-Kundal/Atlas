"""Document details, signed source links and delete (M5), plus S3 presigning with moto."""

import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.api.source_links import SourceGrant, sign
from backend.auth.deps import TenantContext
from backend.config import Settings
from backend.database.models import Chunk, Document, IngestionJob, Role, User
from backend.ingestion.registration import register_source
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.storage import S3Storage, document_prefix
from backend.services.documents import delete_document
from backend.workers.ingest import Worker
from tests.fakes import FakeEmbeddings
from tests.helpers.tenants import World, bearer, build_world, make_client

Sessions = sessionmaker[Session]


@pytest.fixture
def world(committed_sessions: Sessions) -> World:
    return build_world(committed_sessions)


@pytest.fixture
def client(
    world: World, committed_sessions: Sessions, tokenizer_path: Path
) -> Iterator[TestClient]:
    yield from make_client(world, committed_sessions, tokenizer_path)


def count(sessions: Sessions, model: type[Chunk] | type[IngestionJob], doc_id: uuid.UUID) -> int:
    with sessions() as db:
        return (
            db.scalar(select(func.count()).select_from(model).where(model.document_id == doc_id))
            or 0
        )


# ---------- details ----------


def test_details_show_chunks_latest_job_and_provenance(
    client: TestClient, world: World, settings: Settings
) -> None:
    body = client.get(
        f"/documents/{world.a.document_id}", headers=bearer(settings, world.a.member)
    ).json()
    assert body["id"] == str(world.a.document_id)
    assert body["chunk_count"] == 1
    assert body["latest_job"]["id"] == str(world.a.job_id)
    assert body["latest_job"]["state"] == "succeeded"
    assert body["source_metadata"] == {}


# ---------- source links ----------


def test_source_link_downloads_the_original_with_safe_headers(
    client: TestClient, world: World, settings: Settings
) -> None:
    link = client.get(
        f"/documents/{world.a.document_id}/source", headers=bearer(settings, world.a.member)
    ).json()
    assert link["expires_in"] == settings.source_url_ttl_seconds
    assert link["url"].startswith(f"/documents/{world.a.document_id}/source/file?")

    file = client.get(link["url"])
    assert file.status_code == 200
    assert world.a.canary in file.text
    assert file.headers["content-type"].startswith("text/markdown")
    assert file.headers["x-content-type-options"] == "nosniff"
    assert file.headers["content-security-policy"] == "sandbox"
    assert file.headers["cache-control"] == "private, no-store"
    assert file.headers["content-disposition"].startswith("inline; filename*=UTF-8''a%20roadmap.md")


def test_uploaded_html_is_always_downloaded_never_rendered(
    client: TestClient, world: World, settings: Settings, committed_sessions: Sessions
) -> None:
    with committed_sessions() as db:
        reg = register_source(
            db,
            world.storage,
            organization_id=world.a.org_id,
            source_id="page",
            title="page.html",
            data=b"<html><script>alert(1)</script><p>hi</p></html>",
            ext=".html",
            max_attempts=3,
        )
        db.commit()
    url = client.get(
        f"/documents/{reg.document.id}/source", headers=bearer(settings, world.a.member)
    ).json()["url"]
    file = client.get(url)
    assert file.headers["content-disposition"].startswith("attachment;")
    assert file.headers["content-security-policy"] == "sandbox"


def _grant_url(settings: Settings, grant: SourceGrant) -> str:
    return (
        f"/documents/{grant.document_id}/source/file?user={grant.user_id}"
        f"&org={grant.organization_id}&expires={grant.expires}&sig={sign(settings, grant)}"
    )


def test_expired_link_is_404(client: TestClient, world: World, settings: Settings) -> None:
    grant = SourceGrant(
        world.a.member.id, world.a.org_id, world.a.document_id, int(time.time()) - 1
    )
    assert client.get(_grant_url(settings, grant)).status_code == 404


def test_link_of_a_deleted_user_stops_working(
    client: TestClient, world: World, settings: Settings, committed_sessions: Sessions
) -> None:
    grant = SourceGrant(
        world.a.member.id, world.a.org_id, world.a.document_id, int(time.time()) + 60
    )
    url = _grant_url(settings, grant)
    assert client.get(url).status_code == 200
    with committed_sessions() as db:
        db.delete(db.get_one(User, world.a.member.id))
        db.commit()
    assert client.get(url).status_code == 404


def test_link_signed_with_another_secret_is_404(
    client: TestClient, world: World, settings: Settings
) -> None:
    other = settings.model_copy(update={"jwt_secret": settings.jwt_secret.__class__("y" * 64)})
    grant = SourceGrant(
        world.a.member.id, world.a.org_id, world.a.document_id, int(time.time()) + 60
    )
    assert client.get(_grant_url(other, grant)).status_code == 404


def test_s3_presigned_url_is_private_short_lived_and_signed() -> None:
    with mock_aws():
        client = boto3.client("s3", region_name="ap-south-1")
        client.create_bucket(
            Bucket="atlas-test", CreateBucketConfiguration={"LocationConstraint": "ap-south-1"}
        )
        storage = S3Storage("atlas-test", client)
        storage.put("org/doc/abc.pdf", b"%PDF-1.7", "application/pdf")
        url = storage.signed_url(
            "org/doc/abc.pdf",
            expires_in=300,
            content_type="application/pdf",
            disposition="inline; filename*=UTF-8''abc.pdf",
        )
    assert url is not None
    assert "X-Amz-Signature=" in url and "X-Amz-Expires=300" in url
    assert "response-content-disposition=" in url


# ---------- delete ----------


def test_admin_delete_removes_row_chunks_jobs_files_and_search_hits(
    client: TestClient, world: World, settings: Settings, committed_sessions: Sessions
) -> None:
    doc_id = world.a.document_id
    prefix = document_prefix(world.a.org_id, doc_id)
    assert any(k.startswith(prefix) for k in world.storage.objects)

    response = client.delete(f"/documents/{doc_id}", headers=bearer(settings, world.a.admin))
    assert response.status_code == 204

    with committed_sessions() as db:
        assert db.get(Document, doc_id) is None
    assert count(committed_sessions, Chunk, doc_id) == 0
    assert count(committed_sessions, IngestionJob, doc_id) == 0
    assert not any(k.startswith(prefix) for k in world.storage.objects)
    found = client.post(
        "/retrieve",
        json={"query": world.a.canary, "method": "keyword"},
        headers=bearer(settings, world.a.member),
    ).json()["results"]
    assert found == []
    # Tenant B's document and file are untouched.
    assert any(
        k.startswith(document_prefix(world.b.org_id, world.b.document_id))
        for k in world.storage.objects
    )
    again = client.delete(f"/documents/{doc_id}", headers=bearer(settings, world.a.admin))
    assert again.status_code == 404


def test_delete_succeeds_even_if_file_removal_fails(
    client: TestClient, world: World, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(prefix: str) -> int:
        raise OSError("disk unavailable")

    monkeypatch.setattr(world.storage, "delete_prefix", broken)
    response = client.delete(
        f"/documents/{world.a.document_id}", headers=bearer(settings, world.a.admin)
    )
    assert response.status_code == 204  # the row is gone; the orphan file is only logged


class DeletingEmbeddings(FakeEmbeddings):
    """Deletes the document while the worker is embedding it, like a concurrent admin."""

    def __init__(self, on_embed: Callable[[], None]) -> None:
        super().__init__()
        self.on_embed = on_embed

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.on_embed()
        return super().embed_documents(texts)


def test_document_deleted_during_indexing_leaves_nothing_behind(
    world: World,
    committed_sessions: Sessions,
    splitter: TokenAwareSplitter,
    settings: Settings,
) -> None:
    with committed_sessions() as db:
        reg = register_source(
            db,
            world.storage,
            organization_id=world.a.org_id,
            source_id="in-flight",
            title="in flight",
            data=b"Some text that is being indexed right now.",
            ext=".txt",
            max_attempts=3,
        )
        db.commit()
    doc_id = reg.document.id
    admin = TenantContext(world.a.admin.id, world.a.org_id, Role.ADMIN)

    def delete_now() -> None:
        with committed_sessions() as db:
            assert delete_document(db, admin, doc_id)
            db.commit()

    worker = Worker(
        committed_sessions, world.storage, DeletingEmbeddings(delete_now), splitter, settings
    )
    assert worker.run_once() is True  # claimed and handled without crashing

    assert count(committed_sessions, Chunk, doc_id) == 0  # fenced write: nothing written
    with committed_sessions() as db:
        assert db.get(Document, doc_id) is None
    assert worker.run_once() is False  # nothing left to retry
