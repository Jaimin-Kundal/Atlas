"""Login and token validation (M1 acceptance criterion 3)."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext, require_admin
from backend.config import Settings
from backend.database.models import Role, User
from tests.conftest import TEST_PASSWORD, MakeOrg, MakeUser

AuthHeader = Callable[[User], dict[str, str]]


def _token(settings: Settings, secret: str | None = None, **overrides: object) -> str:
    """Build a token by hand so tests can break exactly one property at a time."""
    now = datetime.now(UTC)
    payload: dict[str, object] = {
        "sub": str(uuid.uuid4()),
        "org": str(uuid.uuid4()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(minutes=5),
    }
    payload.update(overrides)
    key = secret or settings.jwt_secret.get_secret_value()
    return jwt.encode(payload, key, algorithm="HS256")


def _get_documents(client: TestClient, token: str) -> int:
    status: int = client.get("/documents", headers={"Authorization": f"Bearer {token}"}).status_code
    return status


# ---------- login ----------


def test_login_returns_token_and_workspace(
    client: TestClient, make_org: MakeOrg, make_user: MakeUser
) -> None:
    org = make_org("acme")
    user = make_user(org, Role.ADMIN)

    resp = client.post("/auth/login", json={"email": user.email, "password": TEST_PASSWORD})

    assert resp.status_code == 200
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    assert body["user"] == {
        "email": user.email,
        "role": "admin",
        "organization": {"slug": "acme", "name": "acme workspace"},
    }
    assert _get_documents(client, body["access_token"]) == 200


def test_login_email_is_case_insensitive(
    client: TestClient, make_org: MakeOrg, make_user: MakeUser
) -> None:
    user = make_user(make_org("acme"))
    resp = client.post(
        "/auth/login", json={"email": f"  {user.email.upper()} ", "password": TEST_PASSWORD}
    )
    assert resp.status_code == 200


def test_wrong_password_and_unknown_email_look_identical(
    client: TestClient, make_org: MakeOrg, make_user: MakeUser
) -> None:
    user = make_user(make_org("acme"))
    wrong_pw = client.post("/auth/login", json={"email": user.email, "password": "nope"})
    unknown = client.post("/auth/login", json={"email": "ghost@x.test", "password": "nope"})

    assert wrong_pw.status_code == unknown.status_code == 401
    assert wrong_pw.json() == unknown.json()  # no user enumeration via the message


# ---------- token validation ----------


def test_missing_token_is_401(client: TestClient) -> None:
    resp = client.get("/documents")
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


def test_garbage_token_is_401(client: TestClient) -> None:
    assert _get_documents(client, "not-a-jwt") == 401


def test_expired_token_is_401(
    client: TestClient, settings: Settings, make_org: MakeOrg, make_user: MakeUser
) -> None:
    user = make_user(make_org("acme"))
    past = datetime.now(UTC) - timedelta(hours=2)
    token = _token(
        settings,
        sub=str(user.id),
        org=str(user.organization_id),
        iat=past,
        exp=past + timedelta(minutes=5),
    )
    assert _get_documents(client, token) == 401


def test_token_signed_with_other_secret_is_401(
    client: TestClient, settings: Settings, make_org: MakeOrg, make_user: MakeUser
) -> None:
    user = make_user(make_org("acme"))
    forged = _token(settings, secret="x" * 48, sub=str(user.id), org=str(user.organization_id))
    assert _get_documents(client, forged) == 401


def test_unsigned_alg_none_token_is_401(
    client: TestClient, settings: Settings, make_org: MakeOrg, make_user: MakeUser
) -> None:
    user = make_user(make_org("acme"))
    now = datetime.now(UTC)
    unsigned = jwt.encode(
        {
            "sub": str(user.id),
            "org": str(user.organization_id),
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
            "iat": now,
            "exp": now + timedelta(minutes=5),
        },
        key=None,
        algorithm="none",
    )
    assert _get_documents(client, unsigned) == 401


@pytest.mark.parametrize("claim", ["aud", "iss"])
def test_wrong_audience_or_issuer_is_401(
    client: TestClient, settings: Settings, make_org: MakeOrg, make_user: MakeUser, claim: str
) -> None:
    user = make_user(make_org("acme"))
    token = _token(
        settings, sub=str(user.id), org=str(user.organization_id), **{claim: "someone-else"}
    )
    assert _get_documents(client, token) == 401


def test_token_for_deleted_user_is_401(
    client: TestClient,
    db: Session,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: AuthHeader,
) -> None:
    user = make_user(make_org("acme"))
    headers = auth_header(user)
    db.delete(user)
    db.flush()
    assert client.get("/documents", headers=headers).status_code == 401


def test_token_claiming_another_org_is_401(
    client: TestClient, settings: Settings, make_org: MakeOrg, make_user: MakeUser
) -> None:
    """A validly signed token whose org claim doesn't match the user's real org is rejected."""
    user = make_user(make_org("acme"))
    other = make_org("globex")
    token = _token(settings, sub=str(user.id), org=str(other.id))
    assert _get_documents(client, token) == 401


# ---------- roles ----------


def test_require_admin_rejects_members() -> None:
    member = TenantContext(user_id=uuid.uuid4(), organization_id=uuid.uuid4(), role=Role.MEMBER)
    with pytest.raises(HTTPException) as exc:
        require_admin(member)
    assert exc.value.status_code == 403


def test_require_admin_accepts_admins() -> None:
    admin = TenantContext(user_id=uuid.uuid4(), organization_id=uuid.uuid4(), role=Role.ADMIN)
    assert require_admin(admin) is admin
