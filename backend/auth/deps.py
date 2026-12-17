"""FastAPI dependencies that turn a bearer token into an immutable TenantContext.

This is the ONLY place a tenant is derived. Endpoints never read an organization id from the
request body, query string or headers; they receive a TenantContext built from the verified token
and the user's current database row.
"""

import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.auth.security import InvalidTokenError, decode_access_token
from backend.config import Settings, get_settings
from backend.database.models import Role, User
from backend.database.session import get_db

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class TenantContext:
    user_id: uuid.UUID
    organization_id: uuid.UUID
    role: Role

    @property
    def is_admin(self) -> bool:
        return self.role is Role.ADMIN


def _unauthorized() -> HTTPException:
    # One generic message for every failure, so responses reveal nothing about why.
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_tenant_context(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TenantContext:
    if credentials is None:
        raise _unauthorized()
    try:
        claims = decode_access_token(settings, credentials.credentials)
    except InvalidTokenError:
        raise _unauthorized() from None

    user = db.get(User, claims.user_id)
    # The user must still exist and still belong to the organization named in the token.
    if user is None or user.organization_id != claims.organization_id:
        raise _unauthorized()
    return TenantContext(
        user_id=user.id, organization_id=user.organization_id, role=Role(user.role)
    )


def require_admin(tenant: Annotated[TenantContext, Depends(get_tenant_context)]) -> TenantContext:
    if not tenant.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required")
    return tenant


CurrentTenant = Annotated[TenantContext, Depends(get_tenant_context)]
AdminTenant = Annotated[TenantContext, Depends(require_admin)]
