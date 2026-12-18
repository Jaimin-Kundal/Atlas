"""Signed, expiring download links for stored originals when storage has no URLs of its own
(local disk in development). In production S3 presigns them instead; the API contract is the same.

A link is issued by GET /documents/{id}/source only AFTER the normal token check, and it carries
exactly what that check established: user, organization, document, expiry. The signature is an
HMAC-SHA256 over those four values, with a key derived from the JWT secret for this purpose only
(so a link signature can never be confused with a token signature). Changing any value, or
waiting past the expiry, invalidates it. The organization used to look up the document comes
from the signed values, i.e. from the original verified token, never from anything unsigned.
"""

import hashlib
import hmac
import uuid
from dataclasses import dataclass

from backend.config import Settings

_PURPOSE = b"atlas/source-link/v1"


@dataclass(frozen=True)
class SourceGrant:
    user_id: uuid.UUID
    organization_id: uuid.UUID
    document_id: uuid.UUID
    expires: int  # Unix seconds


def _key(settings: Settings) -> bytes:
    secret = settings.jwt_secret.get_secret_value().encode()
    return hmac.new(secret, _PURPOSE, hashlib.sha256).digest()


def _message(grant: SourceGrant) -> bytes:
    return f"{grant.user_id}|{grant.organization_id}|{grant.document_id}|{grant.expires}".encode()


def sign(settings: Settings, grant: SourceGrant) -> str:
    return hmac.new(_key(settings), _message(grant), hashlib.sha256).hexdigest()


def verify(settings: Settings, grant: SourceGrant, signature: str, *, now: int) -> bool:
    if grant.expires <= now:
        return False
    return hmac.compare_digest(sign(settings, grant), signature)  # constant-time comparison
