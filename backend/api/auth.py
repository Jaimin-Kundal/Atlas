"""Login: exchange email + password, or a public demo workspace, for a short-lived bearer token."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.api.quotas import login_quota
from backend.api.schemas import (
    DemoInfo,
    DemoLoginRequest,
    LoginRequest,
    LoginResponse,
    OrganizationOut,
    UserOut,
)
from backend.auth.security import create_access_token, verify_password
from backend.config import Settings, get_settings
from backend.database.models import Organization, Role, User
from backend.database.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


def _signed_in(user: User, settings: Settings) -> LoginResponse:
    token = create_access_token(settings, user_id=user.id, organization_id=user.organization_id)
    return LoginResponse(
        access_token=token,
        expires_in=settings.jwt_expire_minutes * 60,
        user=UserOut.model_validate(user),
    )


@router.post("/login", response_model=LoginResponse, dependencies=[Depends(login_quota)])
def login(
    body: LoginRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LoginResponse:
    user = db.scalars(
        select(User)
        .options(joinedload(User.organization))
        .where(User.email == body.email.strip().lower())
    ).one_or_none()

    # Always run one Argon2 verification, even for unknown emails (see verify_password).
    if not verify_password(user.password_hash if user else None, body.password) or user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _signed_in(user, settings)


@router.get("/demo", response_model=DemoInfo)
def demo_info(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DemoInfo:
    """What the login page offers visitors. No workspaces when demo access is off."""
    orgs: list[Organization] = []
    if settings.demo_login_enabled:
        orgs = list(
            db.scalars(
                select(Organization)
                .where(Organization.slug.in_(settings.demo_workspaces))
                .order_by(Organization.slug)
            )
        )
    return DemoInfo(
        workspaces=[OrganizationOut.model_validate(org) for org in orgs],
        searches_per_day=settings.demo_search_quota_per_ip_per_day,
    )


@router.post("/demo", response_model=LoginResponse, dependencies=[Depends(login_quota)])
def demo_login(
    body: DemoLoginRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LoginResponse:
    """Enter a public demo workspace as its read-only member, without a password (ADR-025).

    The workspace must be on the configured list and only the member role is ever used. After
    this, the tenant comes from the token and the user's row like for any other login.
    """
    user = None
    if settings.demo_login_enabled and body.workspace in settings.demo_workspaces:
        user = db.scalars(
            select(User)
            .join(User.organization)
            .options(joinedload(User.organization))
            .where(Organization.slug == body.workspace, User.role == Role.MEMBER.value)
            .order_by(User.email)
            .limit(1)
        ).one_or_none()
    if user is None:  # off, not a demo workspace, or not seeded: the same answer
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    return _signed_in(user, settings)
