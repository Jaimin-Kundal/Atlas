"""Request and response models for the HTTP API."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=1024)


class OrganizationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    slug: str
    name: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    email: str
    role: str
    organization: OrganizationOut


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 (OAuth2 token type, not a password)
    expires_in: int = Field(description="Seconds until the token expires")
    user: UserOut


class DemoLoginRequest(BaseModel):
    workspace: str = Field(min_length=1, max_length=100)


class DemoInfo(BaseModel):
    workspaces: list[OrganizationOut] = Field(description="Empty when demo access is off")
    searches_per_day: int = Field(description="POST /search limit per IP address")


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    source_id: str
    source_url: str | None
    title: str
    status: str
    created_at: datetime
    updated_at: datetime


class DocumentList(BaseModel):
    items: list[DocumentOut]
    limit: int
    offset: int


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: str | None


class UploadResponse(BaseModel):
    document: DocumentOut
    job_id: uuid.UUID | None = Field(description="None when identical content was already present")
    deduplicated: bool


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    state: str
    attempts: int
    max_attempts: int
    last_error: str | None
    created_at: datetime
    updated_at: datetime


# ---------- M3: retrieval ----------

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class RetrieveRequest(BaseModel):
    # Unknown fields are rejected: in particular, a client cannot pass an organization_id.
    model_config = ConfigDict(extra="forbid")

    query: QueryText
    method: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunkOut(BaseModel):
    rank: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    source_url: str | None
    title: str
    page: int | None
    section: str | None
    excerpt: str
    score: float = Field(
        description="keyword: ts_rank_cd; semantic: cosine similarity; hybrid: RRF score. "
        "Not comparable across methods."
    )
    keyword_rank: int | None
    semantic_rank: int | None


class RetrievalTimings(BaseModel):
    embed_ms: float | None
    keyword_ms: float | None
    semantic_ms: float | None
    fusion_ms: float | None
    total_ms: float


class RetrieveResponse(BaseModel):
    query: str
    method: str
    results: list[RetrievedChunkOut]
    timings: RetrievalTimings


# ---------- M4: answers ----------


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no organization_id or prompt overrides

    query: QueryText
    method: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10, description="Context chunks given to the model")


class CitationOut(BaseModel):
    label: str = Field(description="The label the model used, e.g. S1")
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    source_url: str | None
    title: str
    page: int | None
    section: str | None


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class SearchResponse(BaseModel):
    query: str
    method: str
    answer: str = Field(description="Empty when abstained")
    abstained: bool
    abstain_reason: str | None = Field(
        description="no_results | low_similarity | model_abstained | unparseable_output | "
        "missing_citation | invalid_citation | generation_error"
    )
    citations: list[CitationOut]
    sources: list[RetrievedChunkOut] = Field(description="The context chunks, in rank order")
    evidence: str = Field(description="Why the evidence check passed or failed")
    best_similarity: float | None
    model: str | None = Field(description="None when the model was not called")
    usage: TokenUsage | None
    timings: dict[str, float] = Field(description="Milliseconds per stage that ran, plus total_ms")


# ---------- M5: document details, source links ----------


class DocumentDetailOut(DocumentOut):
    chunk_count: int
    latest_job: JobOut | None
    source_metadata: dict[str, object]


class SourceLinkOut(BaseModel):
    url: str = Field(description="Time-limited link to the stored original (S3 or API-signed)")
    expires_in: int = Field(description="Seconds until the link stops working")
    original_url: str | None = Field(description="Public page the document came from, if any")


# ---------- M7: workspace overview, benchmark summary ----------


class CorpusOut(BaseModel):
    dataset: str
    revision: str | None
    license: str | None
    documents: int
    first_imported_at: str | None
    last_imported_at: str | None


class WorkspaceOut(BaseModel):
    slug: str
    name: str
    role: str = Field(description="The caller's role in this workspace")
    documents: dict[str, int] = Field(description="Document count per status")
    total_documents: int
    chunks: int
    corpora: list[CorpusOut] = Field(description="Imported dataset snapshots in this workspace")
    upload_max_bytes: int = Field(description="Largest accepted upload (admins only)")
    upload_extensions: list[str] = Field(description="Accepted upload file extensions")


class MethodResultOut(BaseModel):
    method: str
    questions: int
    means: dict[str, float]
    ci95: dict[str, tuple[float, float]]
    latency_p50_ms: float
    latency_p95_ms: float


class BenchmarkOut(BaseModel):
    available: bool = Field(description="False: no benchmark was measured for this workspace")
    run: str | None = None
    run_at: str | None = None
    split: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    corpus_documents: int | None = None
    corpus_chunks: int | None = None
    methods: list[MethodResultOut] = []
