"""Migrations (M1 acceptance criterion 2), run on a scratch database of their own."""

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import URL, create_engine, inspect

from backend.config import Settings
from backend.database.models import Base
from tests.conftest import alembic_config, drop_database, recreate_database

TABLES = {"organizations", "users", "documents", "chunks", "ingestion_jobs", "usage_counters"}


@pytest.fixture
def scratch_url(settings: Settings) -> Iterator[URL]:
    name = f"{settings.postgres_db}_migration_test"
    yield recreate_database(settings, name)
    drop_database(settings, name)


def _tables(url: URL) -> set[str]:
    engine = create_engine(url)
    try:
        return set(inspect(engine).get_table_names()) - {"alembic_version"}
    finally:
        engine.dispose()


def test_upgrade_downgrade_upgrade(scratch_url: URL) -> None:
    cfg = alembic_config(scratch_url)

    command.upgrade(cfg, "head")
    assert _tables(scratch_url) == TABLES

    command.downgrade(cfg, "base")
    assert _tables(scratch_url) == set()

    command.upgrade(cfg, "head")  # a clean round trip leaves nothing behind
    assert _tables(scratch_url) == TABLES


def test_models_match_migration(scratch_url: URL) -> None:
    """The hand-written migration and the ORM models must describe the same schema."""
    command.upgrade(alembic_config(scratch_url), "head")
    engine = create_engine(scratch_url)
    try:
        with engine.connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    finally:
        engine.dispose()
    assert diff == []
