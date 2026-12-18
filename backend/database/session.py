"""Database engine and request-scoped sessions (sync SQLAlchemy + psycopg 3, ADR-004)."""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Create the engine once per process.

    pool_pre_ping replaces connections that died, e.g. after a database restart.
    """
    settings = get_settings()
    return create_engine(
        settings.database_url(),
        pool_pre_ping=True,
        # No single statement may run longer than this (M5): a runaway query fails instead of
        # holding a connection and locks indefinitely.
        connect_args={"options": f"-c statement_timeout={settings.db_statement_timeout_ms}"},
    )


@lru_cache
def get_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed afterwards."""
    with get_sessionmaker()() as session:
        yield session
