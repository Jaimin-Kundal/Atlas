"""Document endpoints: list (any member) and upload (admins only)."""

import re
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi import status as http
from sqlalchemy.orm import Session

from backend.api.deps import get_storage
from backend.api.schemas import DocumentList, DocumentOut, UploadResponse
from backend.auth.deps import AdminTenant, CurrentTenant
from backend.config import Settings, get_settings
from backend.database.session import get_db
from backend.ingestion.parsing import extension_of
from backend.ingestion.registration import CONTENT_TYPES, register_source
from backend.ingestion.storage import ObjectStorage
from backend.services.documents import list_documents

router = APIRouter(prefix="/documents", tags=["documents"])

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
