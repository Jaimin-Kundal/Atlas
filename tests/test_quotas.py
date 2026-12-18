"""Quotas (M5): fixed windows in Postgres, exact under concurrency, 429 + Retry-After."""

import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.config import Settings
from backend.database.models import UsageCounter
from backend.services.quotas import DAY, MINUTE, QuotaCheck, consume, enforce, window_start
from tests.fakes import answer_json
from tests.helpers.tenants import World, bearer, build_world, make_client

Sessions = sessionmaker[Session]
NOON = datetime(2026, 12, 18, 12, 0, 30, tzinfo=UTC)


def test_windows_are_aligned_to_utc() -> None:
    assert window_start(NOON, MINUTE) == datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    assert window_start(NOON, DAY) == datetime(2026, 12, 18, tzinfo=UTC)


def test_limit_is_enforced_within_a_window_and_resets_after(db: Session) -> None:
    check = QuotaCheck("retrieve:user:test", limit=3, window_seconds=MINUTE)
    results = [consume(db, check, now=NOON).allowed for _ in range(5)]
    assert results == [True, True, True, False, False]  # denied requests still count

    denied = consume(db, check, now=NOON)
    assert denied.count == 6 and denied.reset_at == datetime(2026, 12, 18, 12, 1, tzinfo=UTC)
    assert denied.retry_after_seconds(NOON) == 30

    next_minute = NOON + timedelta(minutes=1)
    assert consume(db, check, now=next_minute).allowed  # a fresh window


def test_enforce_stops_at_the_first_denial_so_global_is_not_spent(db: Session) -> None:
    user = QuotaCheck("search:user:x", limit=1, window_seconds=DAY)
    global_ = QuotaCheck("search:global", limit=100, window_seconds=DAY)
    assert enforce(db, [user, global_], now=NOON) is None
    denial = enforce(db, [user, global_], now=NOON)
    assert denial is not None and denial.scope == "search:user:x"
    assert consume(db, global_, now=NOON).count == 2  # 1 from the allowed call + this one


def test_old_windows_are_cleaned_up(db: Session) -> None:
    check = QuotaCheck("retrieve:user:old", limit=10, window_seconds=MINUTE)
    consume(db, check, now=NOON - timedelta(days=3))
    consume(db, check, now=NOON)  # first request of a new window triggers cleanup
    windows = db.scalars(select(UsageCounter.window_start).where(UsageCounter.scope == check.scope))
    assert list(windows) == [window_start(NOON, MINUTE)]


def test_concurrent_requests_are_counted_exactly(committed_sessions: Sessions) -> None:
    check = QuotaCheck("search:user:race", limit=1000, window_seconds=DAY)
    barrier = threading.Barrier(8)

    def hammer() -> None:
        barrier.wait()  # all threads start together
        for _ in range(25):
            with committed_sessions() as db:
                enforce(db, [check], now=NOON)

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with committed_sessions() as db:
        total = db.scalar(
            select(func.sum(UsageCounter.count)).where(UsageCounter.scope == check.scope)
        )
    assert total == 200  # 8 threads x 25: no lost updates


# ---------- over HTTP ----------


@pytest.fixture
def world(committed_sessions: Sessions) -> World:
    return build_world(committed_sessions)


def client_with(
    world: World, sessions: Sessions, tokenizer_path: Path, settings: Settings, **limits: int
) -> Iterator[TestClient]:
    yield from make_client(world, sessions, tokenizer_path, settings.model_copy(update=limits))


def test_search_per_user_daily_quota_returns_429_with_retry_after(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    for client in client_with(
        world, committed_sessions, tokenizer_path, settings, search_quota_per_user_per_day=2
    ):
        headers = bearer(settings, world.a.member)
        world.chat.replies.extend([answer_json("x [S1]", ["S1"])] * 3)
        codes = [
            client.post("/search", json={"query": "roadmap"}, headers=headers).status_code
            for _ in range(3)
        ]
        assert codes == [200, 200, 429]
        denied = client.post("/search", json={"query": "roadmap"}, headers=headers)
        assert denied.status_code == 429
        assert 0 < int(denied.headers["retry-after"]) <= DAY
        assert "your quota of 2" in denied.json()["detail"]
        assert len(world.chat.calls) <= 2  # denied requests never reach the model

        other = bearer(settings, world.a.admin)  # another user is not affected
        assert client.post("/search", json={"query": "roadmap"}, headers=other).status_code == 200


def test_search_global_quota_applies_across_users_and_tenants(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    for client in client_with(
        world, committed_sessions, tokenizer_path, settings, search_quota_global_per_day=2
    ):
        users = [world.a.member, world.b.member, world.b.admin]
        codes = [
            client.post(
                "/search", json={"query": "roadmap"}, headers=bearer(settings, u)
            ).status_code
            for u in users
        ]
        assert codes == [200, 200, 429]


def test_retrieve_per_minute_quota(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    for client in client_with(
        world, committed_sessions, tokenizer_path, settings, retrieve_quota_per_user_per_minute=3
    ):
        headers = bearer(settings, world.a.member)
        body = {"query": "roadmap", "method": "keyword"}
        codes = [client.post("/retrieve", json=body, headers=headers).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        assert (
            0
            < int(client.post("/retrieve", json=body, headers=headers).headers["retry-after"])
            <= MINUTE
        )


def test_anonymous_requests_do_not_consume_quota(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    for client in client_with(world, committed_sessions, tokenizer_path, settings):
        for _ in range(3):
            assert client.post("/search", json={"query": "x"}).status_code == 401
    with committed_sessions() as db:
        assert db.scalar(select(func.count()).select_from(UsageCounter)) == 0


# ---------- request size limit ----------


def test_large_json_body_is_rejected_before_reading(
    world: World, committed_sessions: Sessions, tokenizer_path: Path, settings: Settings
) -> None:
    for client in client_with(world, committed_sessions, tokenizer_path, settings):
        payload = '{"query": "' + "x" * (settings.max_json_body_bytes + 1) + '"}'
        response = client.post(
            "/search",
            content=payload,
            headers={**bearer(settings, world.a.member), "Content-Type": "application/json"},
        )
        assert response.status_code == 413
    with committed_sessions() as db:  # rejected before auth or quota ran
        assert db.scalar(select(func.count()).select_from(UsageCounter)) == 0
