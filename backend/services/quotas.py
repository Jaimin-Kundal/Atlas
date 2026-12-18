"""Fixed-window quotas stored in Postgres (M5, ADR-020).

    consume("search:user:<uuid>", limit=30, window=1 day)  -> allowed / denied + reset time

Each call is ONE atomic statement: insert the window's row with count 1, or add 1 to it. Postgres
locks the row during the update, so concurrent requests from the same user are counted exactly
(tested with parallel threads). Denied requests are counted too: hammering a quota doesn't reset
it.

Fixed windows are aligned to the Unix epoch (days start at 00:00 UTC). A burst at the end of one
window and the start of the next can reach 2x the limit briefly; acceptable for a demo quota.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.orm import Session

MINUTE = 60
DAY = 24 * 60 * 60
KEEP_OLD_WINDOWS = timedelta(days=2)

_CONSUME_SQL = text(
    """
    INSERT INTO usage_counters (scope, window_start, count)
    VALUES (:scope, :window_start, 1)
    ON CONFLICT (scope, window_start) DO UPDATE SET count = usage_counters.count + 1
    RETURNING count
    """
)
_CLEANUP_SQL = text("DELETE FROM usage_counters WHERE window_start < :cutoff")


@dataclass(frozen=True)
class QuotaCheck:
    scope: str
    limit: int
    window_seconds: int


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    scope: str
    count: int  # requests in this window, including this one
    limit: int
    reset_at: datetime

    def retry_after_seconds(self, now: datetime) -> int:
        return max(1, math.ceil((self.reset_at - now).total_seconds()))


def window_start(now: datetime, window_seconds: int) -> datetime:
    epoch = int(now.timestamp())
    return datetime.fromtimestamp(epoch - epoch % window_seconds, tz=UTC)


def consume(db: Session, check: QuotaCheck, *, now: datetime) -> QuotaDecision:
    start = window_start(now, check.window_seconds)
    count = db.execute(_CONSUME_SQL, {"scope": check.scope, "window_start": start}).scalar_one()
    if count == 1:  # first request of a new window: a cheap moment to drop old windows
        db.execute(_CLEANUP_SQL, {"cutoff": now - KEEP_OLD_WINDOWS})
    return QuotaDecision(
        allowed=count <= check.limit,
        scope=check.scope,
        count=count,
        limit=check.limit,
        reset_at=start + timedelta(seconds=check.window_seconds),
    )


def enforce(
    db: Session, checks: Sequence[QuotaCheck], *, now: datetime | None = None
) -> QuotaDecision | None:
    """Consume each quota in order and commit. Returns the first denial, or None if allowed.

    Order matters: put the per-user check first, so a user who is over their own limit never
    uses up the global quota.
    """
    now = now or datetime.now(UTC)
    denied = None
    for check in checks:
        decision = consume(db, check, now=now)
        if not decision.allowed:
            denied = decision
            break
    db.commit()
    return denied
