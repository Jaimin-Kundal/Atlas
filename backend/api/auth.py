"""POST /auth/login: exchange email + password for a short-lived bearer token."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.api.schemas import LoginRequest, LoginResponse, UserOut
from backend.auth.security import create_access_token, verify_password
from backend.config import Settings, get_settings
from backend.database.models import User
from backend.database.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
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

    token = create_access_token(settings, user_id=user.id, organization_id=user.organization_id)
    return LoginResponse(
        access_token=token,
        expires_in=settings.jwt_expire_minutes * 60,
        user=UserOut.model_validate(user),
    )
