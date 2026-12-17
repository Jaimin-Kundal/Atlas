"""GET /documents: list the caller's own organization's documents."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.api.schemas import DocumentList, DocumentOut
from backend.auth.deps import CurrentTenant
from backend.database.session import get_db
from backend.services.documents import list_documents

router = APIRouter(prefix="/documents", tags=["documents"])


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
