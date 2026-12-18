"""Quota dependencies for the query endpoints: 429 + Retry-After when a limit is reached.

They run after authentication (they need the user from the token) and before the endpoint does
any work, so a denied request costs one database statement and never reaches the model.
"""

from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.auth.deps import CurrentTenant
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


def search_quota(
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """POST /search calls the LLM: per-user and global daily limits (protects the Gemini quota)."""
    _check(
        db,
        [
            QuotaCheck(
                f"search:user:{tenant.user_id}", settings.search_quota_per_user_per_day, DAY
            ),
            QuotaCheck("search:global", settings.search_quota_global_per_day, DAY),
        ],
    )


def retrieve_quota(
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """POST /retrieve is LLM-free but uses CPU (query embedding): a per-user per-minute limit."""
    _check(
        db,
        [
            QuotaCheck(
                f"retrieve:user:{tenant.user_id}",
                settings.retrieve_quota_per_user_per_minute,
                MINUTE,
            )
        ],
    )
