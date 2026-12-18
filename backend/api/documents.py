"""Document endpoints: list, details and source link (any member); upload and delete (admins)."""

import logging
import re
import time
import uuid
from pathlib import PurePosixPath
from typing import Annotated
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi import status as http
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_storage
from backend.api.schemas import (
    DocumentDetailOut,
    DocumentList,
    DocumentOut,
    JobOut,
    SourceLinkOut,
    UploadResponse,
)
from backend.api.source_links import SourceGrant, sign, verify
from backend.auth.deps import AdminTenant, CurrentTenant, TenantContext
from backend.config import Settings, get_settings
from backend.database.models import Role, User
from backend.database.session import get_db
from backend.ingestion.parsing import extension_of
from backend.ingestion.registration import CONTENT_TYPES, register_source
from backend.ingestion.storage import ObjectStorage, StorageError, document_prefix
from backend.services.documents import (
    delete_document,
    document_details,
    get_document,
    list_documents,
)

router = APIRouter(prefix="/documents", tags=["documents"])
log = logging.getLogger(__name__)

TEXT_EXTENSIONS = {ext for ext, ctype in CONTENT_TYPES.items() if ctype.startswith("text/")}


@router.get("", response_model=DocumentList)
def get_documents(
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    docs = list_documents(db, tenant, limit=limit, offset=offset)
    return DocumentList(
        items=[DocumentOut.model_validate(d) for d in docs], limit=limit, offset=offset
    )


def _safe_filename(raw: str | None) -> str:
    """Keep only the base name, without control characters; never trust client paths."""
    name = PurePosixPath((raw or "").replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name in {".", ".."}:
        raise HTTPException(http.HTTP_422_UNPROCESSABLE_CONTENT, "missing file name")
    return name[:255]


def _check_content(data: bytes, ext: str) -> None:
    """Reject files whose content does not match their extension (415)."""
    if ext == ".pdf":
        ok = data.startswith(b"%PDF-")
    else:
        try:
            ok = b"\x00" not in data and bool(data.decode("utf-8").strip())
        except UnicodeDecodeError:
            ok = False
    if not ok:
        raise HTTPException(
            http.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"file content is not valid {ext} content"
        )


@router.post(
    "",
    response_model=UploadResponse,
    status_code=http.HTTP_202_ACCEPTED,
    responses={200: {"description": "Identical content already present; nothing queued"}},
)
def upload_document(
    tenant: AdminTenant,
    db: Annotated[Session, Depends(get_db)],
    storage: Annotated[ObjectStorage, Depends(get_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
    response: Response,
    file: Annotated[UploadFile, File(description="PDF, TXT, MD or HTML")],
    title: Annotated[str | None, Form(max_length=300)] = None,
) -> UploadResponse:
    filename = _safe_filename(file.filename)
    ext = extension_of(filename)
    if ext not in CONTENT_TYPES:
        raise HTTPException(
            http.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"unsupported file type; allowed: {', '.join(sorted(CONTENT_TYPES))}",
        )
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            http.HTTP_413_CONTENT_TOO_LARGE,
            f"file larger than {settings.max_upload_bytes} bytes",
        )
    _check_content(data, ext)

    registration = register_source(
        db,
        storage,
        organization_id=tenant.organization_id,  # tenant from the token, never from the form
        source_id=f"upload:{filename}",
        title=(title or "").strip() or filename,
        data=data,
        ext=ext,
        max_attempts=settings.job_max_attempts,
        metadata={"origin": "upload", "filename": filename, "uploaded_by": str(tenant.user_id)},
    )
    db.commit()
    if registration.deduplicated:
        response.status_code = http.HTTP_200_OK
    return UploadResponse(
        document=DocumentOut.model_validate(registration.document),
        job_id=registration.job.id if registration.job else None,
        deduplicated=registration.deduplicated,
    )


# ---------- M5: one document: details, source link, delete ----------


def _not_found() -> HTTPException:
    # Same answer for "doesn't exist" and "belongs to another tenant": IDs never leak.
    return HTTPException(http.HTTP_404_NOT_FOUND, "document not found")


def _content_type_and_disposition(title: str, key: str) -> tuple[str, str]:
    ext = extension_of(key)
    content_type = CONTENT_TYPES.get(ext, "application/octet-stream")
    filename = title if title.lower().endswith(ext) else f"{title}{ext}"
    # HTML is always downloaded, never rendered: an uploaded page must not run on our origin.
    kind = "attachment" if content_type == "text/html" else "inline"
    return content_type, f"{kind}; filename*=UTF-8''{quote(filename, safe='')}"


@router.get("/{document_id}", response_model=DocumentDetailOut)
def get_document_details(
    document_id: uuid.UUID, tenant: CurrentTenant, db: Annotated[Session, Depends(get_db)]
) -> DocumentDetailOut:
    doc = get_document(db, tenant, document_id)
    if doc is None:
        raise _not_found()
    chunk_count, job = document_details(db, tenant, doc)
    return DocumentDetailOut(
        **DocumentOut.model_validate(doc).model_dump(),
        chunk_count=chunk_count,
        latest_job=JobOut.model_validate(job) if job else None,
        source_metadata=doc.source_metadata,
    )


@router.get("/{document_id}/source", response_model=SourceLinkOut)
def get_source_link(
    document_id: uuid.UUID,
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    storage: Annotated[ObjectStorage, Depends(get_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SourceLinkOut:
    """A short-lived link to the stored original, issued only after the tenant check."""
    doc = get_document(db, tenant, document_id)
    if doc is None or doc.storage_key is None:
        raise _not_found()
    ttl = settings.source_url_ttl_seconds
    content_type, disposition = _content_type_and_disposition(doc.title, doc.storage_key)
    url = storage.signed_url(
        doc.storage_key, expires_in=ttl, content_type=content_type, disposition=disposition
    )
    if url is None:  # local disk: the API signs its own download link
        grant = SourceGrant(tenant.user_id, tenant.organization_id, doc.id, int(time.time()) + ttl)
        query = urlencode(
            {
                "user": grant.user_id,
                "org": grant.organization_id,
                "expires": grant.expires,
                "sig": sign(settings, grant),
            }
        )
        url = f"/documents/{doc.id}/source/file?{query}"
    return SourceLinkOut(url=url, expires_in=ttl, original_url=doc.source_url)


@router.get("/{document_id}/source/file", responses={404: {"description": "Invalid or expired"}})
def download_source(
    document_id: uuid.UUID,
    user: uuid.UUID,
    org: uuid.UUID,
    expires: int,
    sig: Annotated[str, Query(max_length=128)],
    db: Annotated[Session, Depends(get_db)],
    storage: Annotated[ObjectStorage, Depends(get_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Authenticated by the link's signature instead of a bearer token (so a browser can open
    it). Every failure is the same 404."""
    grant = SourceGrant(user, org, document_id, expires)
    if not verify(settings, grant, sig, now=int(time.time())):
        raise _not_found()
    # The signed user must still exist and still belong to the signed organization.
    member = db.scalars(
        select(User).where(User.id == grant.user_id, User.organization_id == grant.organization_id)
    ).one_or_none()
    if member is None:
        raise _not_found()
    tenant = TenantContext(member.id, member.organization_id, Role(member.role))
    doc = get_document(db, tenant, document_id)
    if doc is None or doc.storage_key is None:
        raise _not_found()
    try:
        data = storage.get(doc.storage_key)
    except StorageError:
        raise _not_found() from None
    content_type, disposition = _content_type_and_disposition(doc.title, doc.storage_key)
    return Response(
        content=data,
        media_type=content_type,
        headers={
            "Content-Disposition": disposition,
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",  # no scripts, even if a browser renders it
            "Cache-Control": "private, no-store",
            "Referrer-Policy": "no-referrer",  # the URL carries the signature
        },
    )


@router.delete(
    "/{document_id}",
    status_code=http.HTTP_204_NO_CONTENT,
    responses={404: {"description": "Not found (or another tenant's)"}},
)
def remove_document(
    document_id: uuid.UUID,
    tenant: AdminTenant,
    db: Annotated[Session, Depends(get_db)],
    storage: Annotated[ObjectStorage, Depends(get_storage)],
) -> Response:
    """Admins only. Chunks and jobs go with the row; stored files are removed after commit.

    A worker that is indexing this document at the moment loses its job row, so its fenced write
    fails and it writes nothing (tested).
    """
    if not delete_document(db, tenant, document_id):
        raise _not_found()
    db.commit()  # from here on the document is gone from listing and search
    try:
        storage.delete_prefix(document_prefix(tenant.organization_id, document_id))
    except Exception as exc:  # files are private; an orphan is logged, not fatal
        log.warning("stored files of document %s not deleted: %s", document_id, type(exc).__name__)
    return Response(status_code=http.HTTP_204_NO_CONTENT)
