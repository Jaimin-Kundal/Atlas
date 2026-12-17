"""Alembic environment: runs migrations online against the configured database."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import URL, create_engine, pool

from backend.database.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> URL:
    # Tests pass a URL object via config.attributes; everything else uses the app settings.
    explicit = config.attributes.get("database_url")
    if explicit is not None:
        return explicit  # type: ignore[no-any-return]
    from backend.config import get_settings

    return get_settings().database_url()


def run_migrations_online() -> None:
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    raise SystemExit("Offline (SQL script) migrations are not supported; run against a database.")
run_migrations_online()
