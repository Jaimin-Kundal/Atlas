"""Application settings, loaded from environment variables (and a local .env file in development).

Every secret comes from the environment. Nothing secret has a default value, so a missing secret
fails fast at startup instead of silently running with a weak placeholder.
"""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database. Separate parts (not one URL) so Docker Compose can override just host/port, and
    # so the password is escaped correctly whatever characters it contains.
    postgres_host: str = "localhost"
    postgres_port: int = 5433  # host port published by infra/compose.yaml (5432 may be in use)
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str = "atlas"

    # Authentication.
    jwt_secret: SecretStr = Field(min_length=32, description="HS256 signing key, >= 32 chars")
    jwt_expire_minutes: int = Field(default=60, ge=1, le=24 * 60)
    jwt_issuer: str = "atlas"
    jwt_audience: str = "atlas-api"

    # Embeddings (ADR-002). Changing these requires a new migration and a full reindex.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    def database_url(self, database: str | None = None) -> URL:
        """SQLAlchemy URL for the app database, or for another database on the same server."""
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=database or self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (read once, then cached)."""
    return Settings()  # required values come from the environment / .env
