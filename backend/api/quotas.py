"""Quota dependencies: 429 + Retry-After when a limit is reached.

The query quotas run after authentication (they need the user from the token) and before the
endpoint does any work, so a denied request costs one database statement and never reaches the
model. The login quota runs before the password check, which is deliberately slow (Argon2).
"""

import ipaddress
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.auth.deps import CurrentTenant, TenantContext
from backend.config import Settings, get_settings
from backend.database.session import get_db
from backend.services.quotas import DAY, MINUTE, QuotaCheck, enforce


def _check(db: Session, checks: list[QuotaCheck]) -> None:
    now = datetime.now(UTC)
    denied = enforce(db, checks, now=now)
    if denied is not None:
        who = "global" if denied.scope.endswith(":global") else "your"
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"{who} quota of {denied.limit} requests reached; try again later",
            headers={"Retry-After": str(denied.retry_after_seconds(now))},
        )


def client_ip(request: Request) -> str:
    """The caller's address, used only as a quota key.

    Behind Caddy, uvicorn takes it from X-Forwarded-For (FORWARDED_ALLOW_IPS in
    compose.prod.yaml). Caddy replaces any value the caller sent, so it can't be faked. One IPv6
    customer usually controls a whole /64, so those addresses count as one caller.
    """
    host = request.client.host if request.client else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host  # not an address, e.g. the test client
    if address.version == 6:
        return str(ipaddress.ip_network((address, 64), strict=False))
    return host


ClientIp = Annotated[str, Depends(client_ip)]


def _is_demo_visitor(tenant: TenantContext, settings: Settings) -> bool:
    """With demo access on, member accounts are shared by all visitors (ADR-025)."""
    return settings.demo_login_enabled and not tenant.is_admin


def login_quota(
    ip: ClientIp,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Both login routes: slows password guessing and caps the CPU spent on Argon2."""
    _check(db, [QuotaCheck(f"login:ip:{ip}", settings.login_quota_per_ip_per_minute, MINUTE)])


def search_quota(
    tenant: CurrentTenant,
    ip: ClientIp,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """POST /search calls the LLM: per-caller and global daily limits (protects the Gemini quota).

    A demo visitor's counter has no workspace in it: switching workspace doesn't reset it.
    """
    if _is_demo_visitor(tenant, settings):
        own = QuotaCheck(f"search:ip:{ip}", settings.demo_search_quota_per_ip_per_day, DAY)
    else:
        own = QuotaCheck(
            f"search:user:{tenant.user_id}", settings.search_quota_per_user_per_day, DAY
        )
    _check(db, [own, QuotaCheck("search:global", settings.search_quota_global_per_day, DAY)])


def retrieve_quota(
    tenant: CurrentTenant,
    ip: ClientIp,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """POST /retrieve is LLM-free but uses CPU (query embedding): a per-caller per-minute limit."""
    caller = f"ip:{ip}" if _is_demo_visitor(tenant, settings) else f"user:{tenant.user_id}"
    _check(
        db,
        [QuotaCheck(f"retrieve:{caller}", settings.retrieve_quota_per_user_per_minute, MINUTE)],
    )
