"""POST /retrieve over HTTP: auth, tenant from the token only, validation, response shape."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.api.deps import get_query_embedder, get_query_token_counter
from backend.database.models import Document, Organization, User
from backend.database.session import get_db
from backend.ingestion.tokens import BgeTokenCounter
from backend.main import create_app
from tests.conftest import MakeChunk, MakeOrg, MakeUser
from tests.fakes import FakeEmbeddings

MakeDocument = Callable[..., Document]
AuthHeader = Callable[[User], dict[str, str]]
CANARY = "CANARY-QX42 acquisition target list"
METHODS = ["keyword", "semantic", "hybrid"]
Tenants = tuple[tuple[Organization, User], tuple[Organization, User]]


@pytest.fixture
def api(db: Session, tokenizer_path: Path) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_query_embedder] = FakeEmbeddings
    counter = BgeTokenCounter(tokenizer_path)  # the real tokenizer, for the length check
    app.dependency_overrides[get_query_token_counter] = lambda: counter
    with TestClient(app) as client:
        yield client


@pytest.fixture
def tenants(
    make_org: MakeOrg, make_user: MakeUser, make_document: MakeDocument, make_chunk: MakeChunk
) -> Tenants:
    org_a, org_b = make_org("tenant-a"), make_org("tenant-b")
    make_chunk(make_document(org_a, source_id="secret", title="Secret"), CANARY, page=3)
    make_chunk(make_document(org_b, source_id="public", title="Public"), "target list for B")
    return (org_a, make_user(org_a)), (org_b, make_user(org_b))


def test_requires_authentication(api: TestClient) -> None:
    assert api.post("/retrieve", json={"query": "x"}).status_code == 401


@pytest.mark.parametrize("method", METHODS)
def test_member_gets_ranked_results_with_sources_and_timings(
    api: TestClient, tenants: Tenants, auth_header: AuthHeader, method: str
) -> None:
    (_, member_a), _ = tenants
    response = api.post(
        "/retrieve", json={"query": CANARY, "method": method}, headers=auth_header(member_a)
    )
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == method
    top = body["results"][0]
    assert top["rank"] == 1
    assert (top["source_id"], top["title"], top["page"]) == ("secret", "Secret", 3)
    assert top["excerpt"] == CANARY
    timings = body["timings"]
    assert timings["total_ms"] > 0
    assert (timings["keyword_ms"] is None) == (method == "semantic")
    assert (timings["embed_ms"] is None) == (method == "keyword")
    assert (timings["fusion_ms"] is None) == (method != "hybrid")


@pytest.mark.parametrize("method", METHODS)
def test_other_tenant_never_sees_the_canary(
    api: TestClient, tenants: Tenants, auth_header: AuthHeader, method: str
) -> None:
    _, (_, member_b) = tenants
    response = api.post(
        "/retrieve", json={"query": CANARY, "method": method}, headers=auth_header(member_b)
    )
    assert response.status_code == 200
    results = response.json()["results"]  # (the body also echoes B's own query; that's fine)
    assert "CANARY" not in json.dumps(results)
    assert all(r["source_id"] == "public" for r in results)


def test_organization_cannot_be_chosen_in_the_body(
    api: TestClient, tenants: Tenants, auth_header: AuthHeader
) -> None:
    (org_a, _), (_, member_b) = tenants
    response = api.post(
        "/retrieve",
        json={"query": CANARY, "organization_id": str(org_a.id)},
        headers=auth_header(member_b),
    )
    assert response.status_code == 422  # unknown fields are rejected, not ignored
    assert "CANARY" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 21},
        {"query": "x", "method": "bm25"},
    ],
)
def test_invalid_requests_are_rejected(
    api: TestClient, tenants: Tenants, auth_header: AuthHeader, payload: dict[str, object]
) -> None:
    (_, member_a), _ = tenants
    assert api.post("/retrieve", json=payload, headers=auth_header(member_a)).status_code == 422


def test_query_over_the_model_token_limit_is_rejected(
    api: TestClient, tenants: Tenants, auth_header: AuthHeader
) -> None:
    (_, member_a), _ = tenants
    query = "#" * 1000  # allowed length, but each "#" is a token: 1,008 with the prefix
    response = api.post(
        "/retrieve", json={"query": query, "method": "semantic"}, headers=auth_header(member_a)
    )
    assert response.status_code == 422
    assert "510 model tokens" in response.json()["detail"]


def test_top_k_limits_results(
    api: TestClient,
    tenants: Tenants,
    auth_header: AuthHeader,
    make_chunk: MakeChunk,
    make_document: MakeDocument,
) -> None:
    (org_a, member_a), _ = tenants
    doc = make_document(org_a, source_id="many")
    for i in range(6):
        make_chunk(doc, f"acquisition step {i}")
    response = api.post(
        "/retrieve",
        json={"query": "acquisition", "method": "hybrid", "top_k": 3},
        headers=auth_header(member_a),
    )
    assert [r["rank"] for r in response.json()["results"]] == [1, 2, 3]


def test_long_chunk_text_is_shortened_to_an_excerpt() -> None:
    from backend.api.retrieve import make_excerpt

    text = "word " * 200
    excerpt = make_excerpt(text, limit=50)
    assert excerpt.endswith("…") and len(excerpt) <= 51
    assert not excerpt[:-1].endswith(" ")
    assert make_excerpt("short") == "short"
