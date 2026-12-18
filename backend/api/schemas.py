"""Request and response models for the HTTP API."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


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
