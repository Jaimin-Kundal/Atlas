"""Password hashing (Argon2id) and access tokens (HS256 JWT).

The JWT is only a signed pointer to a user. The tenant used for authorization is always re-read
from the database in ``backend.auth.deps``, so a token cannot grant access to an organization the
user does not belong to (anymore).
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from backend.config import Settings

JWT_ALGORITHM = "HS256"

# argon2-cffi's defaults are Argon2id with RFC 9106 "low memory" parameters.
_hasher = PasswordHasher()

# Verified against when the email is unknown, so "no such user" and "wrong password" take the
# same time and cannot be told apart by an attacker (user enumeration).
_DUMMY_HASH = _hasher.hash("atlas-dummy-password-for-timing-equalization")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """Return True if the password matches. Pass ``None`` for an unknown user."""
    candidate = password_hash if password_hash is not None else _DUMMY_HASH
    try:
        _hasher.verify(candidate, password)  # raises on mismatch
    except (VerificationError, InvalidHashError):
        return False
    return password_hash is not None  # never succeed for an unknown user


@dataclass(frozen=True)
class TokenClaims:
    user_id: uuid.UUID
    organization_id: uuid.UUID


class InvalidTokenError(Exception):
    """Raised for any token problem; callers map it to HTTP 401 without details."""


def create_access_token(
    settings: Settings, *, user_id: uuid.UUID, organization_id: uuid.UUID
) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "org": str(organization_id),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=JWT_ALGORITHM)


def decode_access_token(settings: Settings, token: str) -> TokenClaims:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[JWT_ALGORITHM],  # fixed list: rejects "none" and algorithm-swap tokens
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["sub", "org", "iss", "aud", "iat", "exp"]},
        )
        return TokenClaims(
            user_id=uuid.UUID(payload["sub"]), organization_id=uuid.UUID(payload["org"])
        )
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        raise InvalidTokenError from exc
