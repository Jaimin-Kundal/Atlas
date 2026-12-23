"""Application settings, loaded from environment variables (and a local .env file in development).

Every secret comes from the environment. Nothing secret has a default value, so a missing secret
fails fast at startup instead of silently running with a weak placeholder.
"""

from functools import lru_cache
from typing import Literal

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

    # Embeddings (ADR-002). Changing model, revision or dim requires a migration and a reindex.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_model_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    embedding_dim: int = 384
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    model_dir: str = "data/models"  # the Docker image sets /opt/models (weights baked in)

    # Chunking (ADR-003): bge-small reads at most 512 tokens, 2 of which are [CLS]/[SEP].
    chunk_tokens: int = 450
    chunk_overlap_tokens: int = 50
    chunk_hard_max_tokens: int = 510

    # Object storage (ADR-008).
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_root: str = "data/storage"
    s3_bucket: str | None = None
    s3_region: str | None = None

    # Uploads and ingestion jobs.
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    job_lease_seconds: int = Field(default=300, ge=1)
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    worker_poll_seconds: float = Field(default=2.0, gt=0)

    # Retrieval (M3): each method returns this many candidates; RRF uses k = rrf_k.
    retrieval_candidates: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)

    # Generation (ADR-009, ADR-017). The key comes only from the GOOGLE_API_KEY env var / .env and
    # is never logged; without it POST /search answers 503 and everything else still works.
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Ignored by gemini-3.5-flash-lite ("fixed sampling defaults", seen in the M4 smoke test).
    gemini_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "minimal"
    gemini_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    gemini_timeout_seconds: float = Field(default=30.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # Evidence policy (backend/rag/evidence.py): abstain WITHOUT calling the LLM when no context
    # chunk matched by keyword and the best cosine similarity is below this. 0.65 = middle of the
    # 0.60-0.72 zero-error window on the 45 IBM TRAIN questions vs 20 synthetic off-topic ones
    # (scripts/calibrate_evidence.py, ADR-018). Provisional: recalibrate on the full corpus (M6).
    evidence_min_similarity: float = Field(default=0.65, ge=-1.0, le=1.0)

    # Quotas (M5, ADR-020). Fixed windows stored in Postgres; 429 + Retry-After when exceeded.
    search_quota_per_user_per_day: int = Field(default=30, ge=1)
    search_quota_global_per_day: int = Field(default=300, ge=1)  # protects the Gemini quota
    retrieve_quota_per_user_per_minute: int = Field(default=30, ge=1)
    login_quota_per_ip_per_minute: int = Field(default=10, ge=1)  # password and demo logins

    # Public demo access (ADR-025): anyone may enter these workspaces as the read-only member,
    # without a password. Members then share one account, so their quotas are counted per IP.
    demo_login_enabled: bool = False
    demo_workspaces: tuple[str, ...] = ("ibm-demo", "wix-demo")
    demo_search_quota_per_ip_per_day: int = Field(default=10, ge=1)

    # Request limits and timeouts (M5).
    max_json_body_bytes: int = Field(default=64 * 1024, ge=1024)  # every non-upload request
    db_statement_timeout_ms: int = Field(default=30_000, ge=100)  # any single SQL statement
    source_url_ttl_seconds: int = Field(default=300, ge=10, le=3600)  # signed source links

    # Benchmark summary for the playground (M7): the latest benchmark-test-* folder under this
    # root, filtered to the caller's workspace via this slug -> dataset map (evaluation.questions).
    benchmark_results_root: str = "evaluation/results"
    benchmark_datasets: dict[str, str] = {"ibm-demo": "ibm", "wix-demo": "wix"}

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
