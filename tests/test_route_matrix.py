"""Authorization matrix for EVERY route (M5 acceptance criteria 1 and 2).

`ROUTES` lists each (method, path) the app serves with its access rule and how to call it.
`test_every_route_is_in_the_matrix` enumerates the routes FastAPI really serves and fails if one
is missing here, so a new endpoint can't ship without being added to every check below:

* anonymous, garbage, expired, forged and wrong-audience tokens → 401 on every protected route;
* a read-only member → 403 on every admin route;
* the owner (member or admin as required) → success (positive control);
* another tenant's member AND admin using the owner's resource ID → 404 (never 403, never 200);
* a random (guessed) ID → 404;
* the other tenant's canary text never appears in any response.
"""

import io
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

import jwt
import pytest
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.auth.security import JWT_ALGORITHM
from backend.config import Settings
from backend.main import create_app
from tests.fakes import answer_json
from tests.helpers.tenants import Tenant, World, bearer, build_world, make_client

Sessions = sessionmaker[Session]
Access = Literal["public", "member", "admin", "signed_link"]
DOCS_ROUTES = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}


class Response(Protocol):
    """What the tests read from a test-client response (its concrete class is internal)."""

    @property
    def status_code(self) -> int: ...
    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class Call:
    """How to call a route for `tenant`; `owned_id` replaces the resource ID if given."""

    build: Callable[[Tenant, uuid.UUID | None], dict[str, Any]]


@dataclass(frozen=True)
class RouteSpec:
    access: Access
    owned: bool  # the path contains a tenant-owned resource ID
    call: Call
    ok: int = 200


def _doc(t: Tenant, owned: uuid.UUID | None) -> uuid.UUID:
    return owned or t.document_id


def _upload(t: Tenant, owned: uuid.UUID | None) -> dict[str, Any]:
    note = io.BytesIO(f"notes from {t.name}".encode())
    return {"files": {"file": ("notes.txt", note, "text/plain")}}


ROUTES: dict[tuple[str, str], RouteSpec] = {
    ("GET", "/health"): RouteSpec("public", False, Call(lambda t, o: {"url": "/health"})),
    ("POST", "/auth/login"): RouteSpec(
        "public",
        False,
        Call(lambda t, o: {"url": "/auth/login", "json": {"email": "x@y.z", "password": "x"}}),
        ok=401,  # wrong credentials on purpose: login is public but never leaks
    ),
    ("GET", "/auth/demo"): RouteSpec("public", False, Call(lambda t, o: {"url": "/auth/demo"})),
    ("POST", "/auth/demo"): RouteSpec(
        "public",
        False,
        Call(lambda t, o: {"url": "/auth/demo", "json": {"workspace": "not-a-demo"}}),
        ok=404,  # its own access rules are in test_demo_access.py
    ),
    ("GET", "/documents"): RouteSpec("member", False, Call(lambda t, o: {"url": "/documents"})),
    ("POST", "/documents"): RouteSpec(
        "admin", False, Call(lambda t, o: {"url": "/documents", **_upload(t, o)}), ok=202
    ),
    ("GET", "/documents/{document_id}"): RouteSpec(
        "member", True, Call(lambda t, o: {"url": f"/documents/{_doc(t, o)}"})
    ),
    ("GET", "/documents/{document_id}/source"): RouteSpec(
        "member", True, Call(lambda t, o: {"url": f"/documents/{_doc(t, o)}/source"})
    ),
    ("GET", "/documents/{document_id}/source/file"): RouteSpec(
        "signed_link", True, Call(lambda t, o: {"url": f"/documents/{_doc(t, o)}/source/file"})
    ),
    ("DELETE", "/documents/{document_id}"): RouteSpec(
        "admin", True, Call(lambda t, o: {"url": f"/documents/{_doc(t, o)}"}), ok=204
    ),
    ("GET", "/jobs/{job_id}"): RouteSpec(
        "member", True, Call(lambda t, o: {"url": f"/jobs/{o or t.job_id}"})
    ),
    ("POST", "/retrieve"): RouteSpec(
        "member", False, Call(lambda t, o: {"url": "/retrieve", "json": {"query": t.canary}})
    ),
    ("POST", "/search"): RouteSpec(
        "member", False, Call(lambda t, o: {"url": "/search", "json": {"query": t.canary}})
    ),
    ("GET", "/workspace"): RouteSpec("member", False, Call(lambda t, o: {"url": "/workspace"})),
    ("GET", "/benchmark"): RouteSpec("member", False, Call(lambda t, o: {"url": "/benchmark"})),
}
PROTECTED = [k for k, v in ROUTES.items() if v.access in ("member", "admin")]
ADMIN_ONLY = [k for k, v in ROUTES.items() if v.access == "admin"]
OWNED = [k for k, v in ROUTES.items() if v.owned and v.access != "signed_link"]


def served_routes() -> set[tuple[str, str]]:
    found = set()
    for context in iter_route_contexts(create_app().routes):
        path = getattr(context, "path", None)
        if path is None or path in DOCS_ROUTES:
            continue
        for method in getattr(context, "methods", None) or []:
            if method != "HEAD":
                found.add((method, path))
    return found


@pytest.fixture
def world(committed_sessions: Sessions) -> World:
    return build_world(committed_sessions)


@pytest.fixture
def client(
    world: World, committed_sessions: Sessions, tokenizer_path: Path
) -> Iterator[TestClient]:
    yield from make_client(world, committed_sessions, tokenizer_path)


def send(
    client: TestClient,
    route: tuple[str, str],
    tenant: Tenant,
    headers: dict[str, str] | None = None,
    owned: uuid.UUID | None = None,
) -> Response:
    request = ROUTES[route].call.build(tenant, owned)
    return client.request(route[0], headers=headers or {}, **request)


def owned_id(route: tuple[str, str], tenant: Tenant) -> uuid.UUID:
    return tenant.job_id if route[1].startswith("/jobs") else tenant.document_id


# ---------- criterion 2: no route escapes the matrix ----------


def test_every_route_is_in_the_matrix() -> None:
    served = served_routes()
    assert served == set(ROUTES), (
        f"routes without authorization tests: {sorted(served - set(ROUTES))}; "
        f"stale entries: {sorted(set(ROUTES) - served)}"
    )


# ---------- authentication ----------


def _tokens(settings: Settings, tenant: Tenant) -> dict[str, dict[str, str]]:
    now = datetime.now(UTC)
    base = {
        "sub": str(tenant.member.id),
        "org": str(tenant.org_id),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(minutes=5),
    }
    secret = settings.jwt_secret.get_secret_value()

    def token(payload: dict[str, Any], key: str = secret) -> dict[str, str]:
        return {"Authorization": f"Bearer {jwt.encode(payload, key, algorithm=JWT_ALGORITHM)}"}

    return {
        "none": {},
        "garbage": {"Authorization": "Bearer not-a-jwt"},
        "expired": token(
            {**base, "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1)}
        ),
        "forged": token(base, key="x" * 64),  # signed with the wrong secret
        "wrong_audience": token({**base, "aud": "someone-else"}),
    }


@pytest.mark.parametrize("route", PROTECTED, ids=[f"{m} {p}" for m, p in PROTECTED])
def test_protected_routes_reject_bad_credentials(
    client: TestClient, world: World, settings: Settings, route: tuple[str, str]
) -> None:
    for name, headers in _tokens(settings, world.a).items():
        response = send(client, route, world.a, headers)
        assert response.status_code == 401, f"{name}: {response.status_code} {response.text}"
        assert world.a.canary not in response.text


# ---------- roles ----------


@pytest.mark.parametrize("route", ADMIN_ONLY, ids=[f"{m} {p}" for m, p in ADMIN_ONLY])
def test_members_cannot_use_admin_routes(
    client: TestClient, world: World, settings: Settings, route: tuple[str, str]
) -> None:
    response = send(client, route, world.a, bearer(settings, world.a.member))
    assert response.status_code == 403
    with client:  # the document still exists afterwards (nothing was changed)
        detail = client.get(
            f"/documents/{world.a.document_id}", headers=bearer(settings, world.a.member)
        )
    assert detail.status_code == 200


@pytest.mark.parametrize("route", PROTECTED, ids=[f"{m} {p}" for m, p in PROTECTED])
def test_owner_succeeds(
    client: TestClient, world: World, settings: Settings, route: tuple[str, str]
) -> None:
    """Positive control: without it, a route that always fails would pass every test above."""
    world.chat.replies.append(answer_json("From the roadmap [S1].", ["S1"]))
    user = world.a.admin if ROUTES[route].access == "admin" else world.a.member
    response = send(client, route, world.a, bearer(settings, user))
    assert response.status_code == ROUTES[route].ok, response.text


# ---------- criterion 1: cross-tenant access and guessed IDs ----------


@pytest.mark.parametrize("route", OWNED, ids=[f"{m} {p}" for m, p in OWNED])
def test_other_tenant_and_guessed_ids_get_404(
    client: TestClient, world: World, settings: Settings, route: tuple[str, str]
) -> None:
    a_resource = owned_id(route, world.a)
    admin_only = ROUTES[route].access == "admin"
    for intruder in (world.b.member, world.b.admin):
        response = send(client, route, world.b, bearer(settings, intruder), owned=a_resource)
        assert world.a.canary not in response.text
        if admin_only and intruder is world.b.member:
            continue  # role check comes first; see the test below
        assert response.status_code == 404, f"{intruder.role}: {response.status_code}"
    guessed = send(client, route, world.a, bearer(settings, world.a.admin), owned=uuid.uuid4())
    assert guessed.status_code == 404
    # A's resource is untouched (matters for DELETE).
    detail = client.get(
        f"/documents/{world.a.document_id}", headers=bearer(settings, world.a.member)
    )
    assert detail.status_code == 200


@pytest.mark.parametrize("route", [r for r in ADMIN_ONLY if ROUTES[r].owned])
def test_member_on_admin_route_gets_the_same_answer_for_any_id(
    client: TestClient, world: World, settings: Settings, route: tuple[str, str]
) -> None:
    """The role check runs before any lookup, so a member's 403 is identical for their own ID,
    another tenant's ID and a random one: it reveals nothing about which IDs exist (ADR-021)."""
    member = bearer(settings, world.b.member)
    answers = {
        (r.status_code, r.text)
        for r in (
            send(client, route, world.b, member, owned=world.b.document_id),
            send(client, route, world.b, member, owned=world.a.document_id),
            send(client, route, world.b, member, owned=uuid.uuid4()),
        )
    }
    assert answers == {(403, '{"detail":"Admin role required"}')}


@pytest.mark.parametrize("method", ["keyword", "semantic", "hybrid"])
@pytest.mark.parametrize("path", ["/retrieve", "/search"])
def test_queries_never_return_or_prompt_with_the_other_tenants_canary(
    client: TestClient, world: World, settings: Settings, path: str, method: str
) -> None:
    world.chat.replies.append(answer_json("Only B's roadmap [S1].", ["S1"]))
    response = client.post(
        path,
        json={"query": world.a.canary, "method": method},
        headers=bearer(settings, world.b.member),
    )
    assert response.status_code == 200
    body = response.json()
    results = body.get("results", body.get("sources", []))
    assert all(world.a.canary not in str(r) for r in results)
    assert world.a.canary not in str(body.get("citations", [])) + str(body.get("answer", ""))
    for call in world.chat.calls:  # nothing of A's ever reaches the model
        assert world.a.canary not in str(call[1].content).split("Question:")[0]


def test_document_list_only_shows_own_documents(
    client: TestClient, world: World, settings: Settings
) -> None:
    items = client.get("/documents", headers=bearer(settings, world.b.member)).json()["items"]
    assert [i["id"] for i in items] == [str(world.b.document_id)]


# ---------- signed source links ----------


def _link(client: TestClient, settings: Settings, tenant: Tenant) -> str:
    response = client.get(
        f"/documents/{tenant.document_id}/source", headers=bearer(settings, tenant.member)
    )
    assert response.status_code == 200
    return str(response.json()["url"])


def test_signed_link_downloads_only_with_a_valid_signature(
    client: TestClient, world: World, settings: Settings
) -> None:
    url = _link(client, settings, world.a)
    ok = client.get(url)  # no bearer token: the signature is the credential
    assert ok.status_code == 200 and world.a.canary in ok.text

    path, query = url.split("?")
    params = dict(p.split("=") for p in query.split("&"))
    tampered = {
        "sig": {**params, "sig": "0" * 64},
        "expires": {**params, "expires": str(int(params["expires"]) + 3600)},
        "org": {**params, "org": str(world.b.org_id)},
        "user": {**params, "user": str(world.b.member.id)},
        "missing sig": {k: v for k, v in params.items() if k != "sig"},
    }
    for name, changed in tampered.items():
        response = client.get(path, params=changed)
        assert response.status_code in (404, 422), name  # 422 only when a field is missing
        assert world.a.canary not in response.text, name


def test_valid_link_of_tenant_b_cannot_open_tenant_a_document(
    client: TestClient, world: World, settings: Settings
) -> None:
    """B's own link is validly signed, but for B's organization: swapping in A's document ID
    fails twice over (the signature covers the document ID, and the lookup is B-scoped)."""
    url = _link(client, settings, world.b)
    swapped = url.replace(str(world.b.document_id), str(world.a.document_id))
    response = client.get(swapped)
    assert response.status_code == 404
    assert world.a.canary not in response.text


def test_anonymous_requests_never_see_canaries(client: TestClient, world: World) -> None:
    for route, spec in ROUTES.items():
        if spec.access == "public":
            continue
        response = send(client, route, world.a)
        assert world.a.canary not in response.text, route
        assert response.status_code in (401, 404, 422), (route, response.status_code)
