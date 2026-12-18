"""POST /documents (admin upload) and GET /jobs/{id} (M2 acceptance criterion 6 + isolation)."""

import uuid
from collections.abc import Callable, Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.deps import get_storage
from backend.api.limits import MaxBodySizeMiddleware
from backend.config import Settings, get_settings
from backend.database.models import Role, User
from tests.conftest import MakeOrg, MakeUser
from tests.fakes import MemoryStorage
from tests.test_parsing import make_pdf

AuthHeader = Callable[[User], dict[str, str]]


@pytest.fixture
def storage(client: TestClient) -> Iterator[MemoryStorage]:
    store = MemoryStorage()
    app = client.app
    assert isinstance(app, FastAPI)
    app.dependency_overrides[get_storage] = lambda: store
    yield store


@pytest.fixture
def admin(make_org: MakeOrg, make_user: MakeUser) -> User:
    return make_user(make_org("acme"), Role.ADMIN)


def test_admin_upload_queues_a_job(
    client: TestClient, storage: MemoryStorage, admin: User, auth_header: AuthHeader
) -> None:
    resp = client.post(
        "/documents",
        headers=auth_header(admin),
        files={"file": ("guide.md", b"# Guide\nHello")},
        data={"title": "Admin guide"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["deduplicated"] is False
    assert body["document"]["title"] == "Admin guide"
    assert body["document"]["status"] == "pending"
    (key,) = storage.objects
    assert key.startswith(f"{admin.organization_id}/{body['document']['id']}/")  # tenant prefix

    job = client.get(f"/jobs/{body['job_id']}", headers=auth_header(admin))
    assert job.status_code == 200
    assert job.json()["state"] == "queued"


def test_same_upload_twice_is_deduplicated(
    client: TestClient, storage: MemoryStorage, admin: User, auth_header: AuthHeader
) -> None:
    files = {"file": ("a.txt", b"same content")}
    first = client.post("/documents", headers=auth_header(admin), files=files)
    second = client.post("/documents", headers=auth_header(admin), files=files)
    assert (first.status_code, second.status_code) == (202, 200)
    assert second.json()["deduplicated"] is True
    assert second.json()["job_id"] is None
    assert len(storage.objects) == 1


def test_pdf_upload_is_accepted(
    client: TestClient, storage: MemoryStorage, admin: User, auth_header: AuthHeader
) -> None:
    resp = client.post(
        "/documents",
        headers=auth_header(admin),
        files={"file": ("manual.pdf", make_pdf(["Page one"]))},
    )
    assert resp.status_code == 202


def test_member_cannot_upload(
    client: TestClient,
    storage: MemoryStorage,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: AuthHeader,
) -> None:
    member = make_user(make_org("acme"), Role.MEMBER)
    resp = client.post(
        "/documents", headers=auth_header(member), files={"file": ("a.txt", b"hello")}
    )
    assert resp.status_code == 403
    assert storage.objects == {}


def test_anonymous_upload_is_rejected(client: TestClient, storage: MemoryStorage) -> None:
    assert client.post("/documents", files={"file": ("a.txt", b"x")}).status_code == 401


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("virus.exe", b"MZ\x90\x00"),
        ("noext", b"hello"),
        ("fake.pdf", b"this is not a pdf"),
        ("binary.txt", b"\x00\x01\x02"),
        ("latin1.md", "caf\xe9".encode("latin-1")),
        ("empty.txt", b"   "),
    ],
)
def test_unsupported_or_mismatched_files_get_415(
    client: TestClient,
    storage: MemoryStorage,
    admin: User,
    auth_header: AuthHeader,
    name: str,
    data: bytes,
) -> None:
    resp = client.post("/documents", headers=auth_header(admin), files={"file": (name, data)})
    assert resp.status_code == 415
    assert storage.objects == {}


def test_oversized_file_gets_413(
    client: TestClient,
    storage: MemoryStorage,
    admin: User,
    auth_header: AuthHeader,
    settings: Settings,
) -> None:
    app = client.app
    assert isinstance(app, FastAPI)
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(
        update={"max_upload_bytes": 100}
    )
    resp = client.post(
        "/documents", headers=auth_header(admin), files={"file": ("big.txt", b"a" * 101)}
    )
    assert resp.status_code == 413
    assert storage.objects == {}


def test_body_size_middleware_rejects_before_reading() -> None:
    app = FastAPI()

    @app.post("/echo")
    def echo() -> dict[str, str]:  # pragma: no cover - must never run
        raise AssertionError("handler reached")

    app.add_middleware(MaxBodySizeMiddleware, max_bytes=10)
    with TestClient(app) as small:
        resp = small.post("/echo", content=b"x" * 200_000)
    assert resp.status_code == 413


def test_path_in_filename_is_stripped(
    client: TestClient, storage: MemoryStorage, admin: User, auth_header: AuthHeader
) -> None:
    resp = client.post(
        "/documents",
        headers=auth_header(admin),
        files={"file": ("../../etc/notes.txt", b"hello")},
    )
    assert resp.status_code == 202
    assert resp.json()["document"]["source_id"] == "upload:notes.txt"


def test_other_tenants_job_is_404(
    client: TestClient,
    storage: MemoryStorage,
    admin: User,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: AuthHeader,
) -> None:
    job_id = client.post(
        "/documents", headers=auth_header(admin), files={"file": ("a.txt", b"secret")}
    ).json()["job_id"]
    outsider = make_user(make_org("globex"), Role.ADMIN)

    assert client.get(f"/jobs/{job_id}", headers=auth_header(outsider)).status_code == 404
    assert client.get(f"/jobs/{uuid.uuid4()}", headers=auth_header(admin)).status_code == 404


def test_uploaded_document_is_listed_only_for_its_tenant(
    client: TestClient,
    storage: MemoryStorage,
    admin: User,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: AuthHeader,
) -> None:
    client.post("/documents", headers=auth_header(admin), files={"file": ("a.txt", b"secret")})
    outsider = make_user(make_org("globex"))
    assert client.get("/documents", headers=auth_header(outsider)).json()["items"] == []
    assert len(client.get("/documents", headers=auth_header(admin)).json()["items"]) == 1
