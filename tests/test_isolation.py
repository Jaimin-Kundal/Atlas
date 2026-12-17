"""Tenant isolation (M1 acceptance criteria 4 and 5). Extended in M5 to every endpoint.

Each tenant gets a "canary" document whose title would be obvious if it ever leaked.
"""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.models import (
    EMBEDDING_DIM,
    Chunk,
    Document,
    IngestionJob,
    Organization,
    User,
)
from tests.conftest import MakeOrg, MakeUser

MakeDocument = Callable[..., Document]
AuthHeader = Callable[[User], dict[str, str]]
Tenant = tuple[Organization, User, Document]  # (org, member user, canary document)
TwoTenants = tuple[Tenant, Tenant]


@pytest.fixture
def two_tenants(make_org: MakeOrg, make_user: MakeUser, make_document: MakeDocument) -> TwoTenants:
    org_a, org_b = make_org("tenant-a"), make_org("tenant-b")
    canary_a = make_document(org_a, source_id="canary", title="CANARY-A secret")
    canary_b = make_document(org_b, source_id="canary", title="CANARY-B secret")
    return (org_a, make_user(org_a), canary_a), (org_b, make_user(org_b), canary_b)


def _chunk(org: Organization, doc: Document) -> Chunk:
    return Chunk(
        organization_id=org.id,
        document_id=doc.id,
        chunk_index=0,
        text="hello",
        token_count=1,
        embedding=[0.0] * EMBEDDING_DIM,
    )


# ---------- API level ----------


def test_list_documents_only_returns_own_tenant(
    client: TestClient, two_tenants: TwoTenants, auth_header: AuthHeader
) -> None:
    (_, user_a, canary_a), (_, user_b, canary_b) = two_tenants

    seen_by_a = client.get("/documents", headers=auth_header(user_a)).json()["items"]
    seen_by_b = client.get("/documents", headers=auth_header(user_b)).json()["items"]

    assert [d["id"] for d in seen_by_a] == [str(canary_a.id)]
    assert [d["id"] for d in seen_by_b] == [str(canary_b.id)]


def test_tenant_cannot_be_chosen_by_request_parameters(
    client: TestClient, two_tenants: TwoTenants, auth_header: AuthHeader
) -> None:
    """Sneaking another org's id into the query string or headers changes nothing."""
    (_, user_a, canary_a), (org_b, _, _) = two_tenants
    headers = {**auth_header(user_a), "X-Organization-Id": str(org_b.id)}

    resp = client.get(
        "/documents",
        params={"organization_id": str(org_b.id), "org": str(org_b.id)},
        headers=headers,
    )

    assert resp.status_code == 200
    assert [d["id"] for d in resp.json()["items"]] == [str(canary_a.id)]


# ---------- database level ----------


def test_chunk_cannot_reference_another_tenants_document(
    db: Session, two_tenants: TwoTenants
) -> None:
    (org_a, _, _), (_, _, canary_b) = two_tenants
    with pytest.raises(IntegrityError, match="fk_chunks_document_same_org"), db.begin_nested():
        db.add(_chunk(org_a, canary_b))  # org A's chunk pointing at org B's document
        db.flush()


def test_chunk_for_own_document_is_accepted(db: Session, two_tenants: TwoTenants) -> None:
    (org_a, _, canary_a), _ = two_tenants
    db.add(_chunk(org_a, canary_a))
    db.flush()  # no error


def test_job_cannot_reference_another_tenants_document(
    db: Session, two_tenants: TwoTenants
) -> None:
    (org_a, _, _), (_, _, canary_b) = two_tenants
    with pytest.raises(IntegrityError, match="fk_jobs_document_same_org"), db.begin_nested():
        db.add(IngestionJob(organization_id=org_a.id, document_id=canary_b.id))
        db.flush()


def test_source_id_is_unique_per_tenant_not_globally(
    db: Session, two_tenants: TwoTenants, make_document: MakeDocument
) -> None:
    # The fixture already created source_id="canary" in BOTH tenants: allowed.
    (org_a, _, _), _ = two_tenants
    with pytest.raises(IntegrityError, match="uq_documents_org_source"), db.begin_nested():
        make_document(org_a, source_id="canary")  # a second one in the SAME tenant: rejected


def test_generated_fts_columns_are_filled_by_postgres(db: Session, two_tenants: TwoTenants) -> None:
    (org_a, _, canary_a), _ = two_tenants
    chunk = _chunk(org_a, canary_a)
    chunk.text = "Deploying models with the watsonx.ai CLI"
    db.add(chunk)
    db.flush()
    db.refresh(chunk)
    assert "deploy" in chunk.fts_english  # stemmed by the english configuration
    assert "deploying" in chunk.fts_simple  # kept verbatim by the simple configuration
