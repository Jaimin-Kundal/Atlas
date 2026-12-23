"""Public demo access (ADR-025): passwordless read-only login, with quotas per IP address."""

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from starlette.requests import Request

from backend.api.quotas import client_ip
from backend.config import Settings
from tests.fakes import answer_json
from tests.helpers.tenants import World, bearer, build_world, make_client

Sessions = sessionmaker[Session]
Visitor = Callable[[str], TestClient]  # IP address -> client connecting from it

ALICE, BOB = "203.0.113.5", "198.51.100.7"


@pytest.fixture
def world(committed_sessions: Sessions) -> World:
    return build_world(committed_sessions)


def _slug(world: World, tenant: str) -> str:
    return str(getattr(world, tenant).member.email.split("@")[1].removesuffix(".test"))


@pytest.fixture
def demo_settings(world: World, settings: Settings) -> Settings:
    """Only tenant A is a public demo workspace; tenant B is private."""
    return settings.model_copy(
        update={
            "demo_login_enabled": True,
            "demo_workspaces": (_slug(world, "a"),),
            "demo_search_quota_per_ip_per_day": 2,
            "retrieve_quota_per_user_per_minute": 2,
            "login_quota_per_ip_per_minute": 3,
        }
    )


def _from_ip(client: TestClient, ip: str) -> TestClient:
    return TestClient(client.app, client=(ip, 50000))


@pytest.fixture
def visitor(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, demo_settings: Settings
) -> Iterator[Visitor]:
    for client in make_client(world, committed_sessions, tokenizer_path, demo_settings):
        yield partial(_from_ip, client)


def _enter(client: TestClient, slug: str) -> dict[str, str]:
    response = client.post("/auth/demo", json={"workspace": slug})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _search(client: TestClient, headers: dict[str, str]) -> int:
    return client.post("/search", json={"query": "roadmap"}, headers=headers).status_code


# ---------- who gets in, and as what ----------


def test_demo_access_is_off_by_default(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    assert Settings.model_fields["demo_login_enabled"].default is False
    off = settings.model_copy(
        update={"demo_login_enabled": False, "demo_workspaces": (_slug(world, "a"),)}
    )
    for client in make_client(world, committed_sessions, tokenizer_path, off):
        assert client.get("/auth/demo").json()["workspaces"] == []
        response = client.post("/auth/demo", json={"workspace": _slug(world, "a")})
        assert response.status_code == 404


def test_login_page_info_lists_only_demo_workspaces(visitor: Visitor, world: World) -> None:
    assert visitor(ALICE).get("/auth/demo").json() == {
        "workspaces": [{"slug": _slug(world, "a"), "name": "tenant a"}],
        "searches_per_day": 2,
    }


def test_private_and_unknown_workspaces_get_the_same_404(visitor: Visitor, world: World) -> None:
    client = visitor(ALICE)
    private = client.post("/auth/demo", json={"workspace": _slug(world, "b")})
    unknown = client.post("/auth/demo", json={"workspace": "no-such-workspace"})
    assert private.status_code == unknown.status_code == 404
    assert private.json() == unknown.json()


def test_visitor_is_a_read_only_member_of_that_workspace(visitor: Visitor, world: World) -> None:
    client = visitor(ALICE)
    response = client.post(
        "/auth/demo",
        # Extra fields can't raise the role or change the tenant.
        json={"workspace": _slug(world, "a"), "role": "admin", "organization_id": "x"},
    )
    assert response.json()["user"]["role"] == "member"
    headers = {"Authorization": f"Bearer {response.json()['access_token']}"}

    items = client.get("/documents", headers=headers).json()["items"]
    assert [d["id"] for d in items] == [str(world.a.document_id)]
    assert client.get(f"/documents/{world.b.document_id}", headers=headers).status_code == 404
    assert client.delete(f"/documents/{world.a.document_id}", headers=headers).status_code == 403
    upload = {"file": ("n.txt", b"hello", "text/plain")}
    assert client.post("/documents", files=upload, headers=headers).status_code == 403


# ---------- quotas per IP ----------


def test_search_quota_is_per_ip_not_per_shared_account(visitor: Visitor, world: World) -> None:
    world.chat.replies.extend([answer_json("x [S1]", ["S1"])] * 3)
    alice, bob = visitor(ALICE), visitor(BOB)
    slug = _slug(world, "a")
    headers = _enter(alice, slug)
    assert [_search(alice, headers) for _ in range(3)] == [200, 200, 429]
    assert _search(alice, _enter(alice, slug)) == 429  # a new session doesn't reset it
    assert _search(bob, _enter(bob, slug)) == 200  # same account, another address
    assert len(world.chat.calls) == 3  # denied searches never reach the model


def test_switching_workspace_does_not_reset_the_search_quota(
    world: World,
    committed_sessions: Sessions,
    tokenizer_path: Path,
    demo_settings: Settings,
) -> None:
    both = demo_settings.model_copy(
        update={"demo_workspaces": (_slug(world, "a"), _slug(world, "b"))}
    )
    world.chat.replies.extend([answer_json("x [S1]", ["S1"])] * 2)
    for client in make_client(world, committed_sessions, tokenizer_path, both):
        in_a, in_b = _enter(client, _slug(world, "a")), _enter(client, _slug(world, "b"))
        assert [_search(client, h) for h in (in_a, in_b, in_a, in_b)] == [200, 200, 429, 429]


def test_a_forwarded_header_from_the_caller_is_ignored(visitor: Visitor, world: World) -> None:
    """The app never reads the header itself; only uvicorn does, from Caddy (see client_ip)."""
    client = visitor(ALICE)
    headers = _enter(client, _slug(world, "a"))
    body = {"query": "roadmap", "method": "keyword"}
    codes = [
        client.post(
            "/retrieve", json=body, headers={**headers, "X-Forwarded-For": f"192.0.2.{i}"}
        ).status_code
        for i in range(3)
    ]
    assert codes == [200, 200, 429]


def test_global_search_quota_still_applies_to_visitors(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, demo_settings: Settings
) -> None:
    capped = demo_settings.model_copy(update={"search_quota_global_per_day": 1})
    world.chat.replies.append(answer_json("x [S1]", ["S1"]))
    for client in make_client(world, committed_sessions, tokenizer_path, capped):
        codes = []
        for ip in (ALICE, BOB):
            guest = _from_ip(client, ip)
            codes.append(_search(guest, _enter(guest, _slug(world, "a"))))
        assert codes == [200, 429]


def test_admins_keep_their_own_quota(
    visitor: Visitor, world: World, demo_settings: Settings
) -> None:
    world.chat.replies.extend([answer_json("x [S1]", ["S1"])] * 3)
    admin = bearer(demo_settings, world.a.admin)
    assert [_search(visitor(ALICE), admin) for _ in range(3)] == [200, 200, 200]


def test_login_attempts_are_limited_per_ip_across_both_routes(
    visitor: Visitor, world: World
) -> None:
    alice = visitor(ALICE)
    wrong = {"email": world.a.admin.email, "password": "guess"}
    _enter(alice, _slug(world, "a"))
    codes = [alice.post("/auth/login", json=wrong).status_code for _ in range(3)]
    assert codes == [401, 401, 429]
    assert visitor(BOB).post("/auth/login", json=wrong).status_code == 401


@pytest.mark.parametrize(
    ("host", "key"),
    [
        ("203.0.113.5", "203.0.113.5"),
        ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),  # one customer's /64 is one caller
        ("2001:db8:1:2:bbbb::9", "2001:db8:1:2::/64"),
        ("testclient", "testclient"),
    ],
)
def test_client_ip_key(host: str, key: str) -> None:
    assert client_ip(Request({"type": "http", "headers": [], "client": (host, 1)})) == key
