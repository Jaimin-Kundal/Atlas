"""Tenant-scoped document queries.

Rule (CLAUDE.md): every function here takes a required TenantContext and filters by
organization_id in SQL. There are deliberately no unscoped helpers such as "get document by id".
"""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import Document


def list_documents(
    db: Session, tenant: TenantContext, *, limit: int = 100, offset: int = 0
) -> Sequence[Document]:
    stmt = (
        select(Document)
        .where(Document.organization_id == tenant.organization_id)
        .order_by(Document.created_at.desc(), Document.id)  # id breaks ties deterministically
        .limit(limit)
        .offset(offset)
    )
    return db.scalars(stmt).all()
