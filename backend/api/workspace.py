"""GET /workspace and GET /benchmark: read-only facts about the caller's own workspace (M7).

The organization always comes from the verified token (CurrentTenant), never from the request.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.schemas import BenchmarkOut, CorpusOut, MethodResultOut, WorkspaceOut
from backend.auth.deps import CurrentTenant
from backend.config import Settings, get_settings
from backend.database.session import get_db
from backend.ingestion.registration import CONTENT_TYPES
from backend.services.benchmark import load_benchmark
from backend.services.workspace import get_organization, workspace_overview

router = APIRouter(tags=["workspace"])


@router.get("/workspace", response_model=WorkspaceOut)
def read_workspace(
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> WorkspaceOut:
    overview = workspace_overview(db, tenant)
    return WorkspaceOut(
        slug=overview.organization.slug,
        name=overview.organization.name,
        role=tenant.role.value,
        documents=overview.status_counts,
        total_documents=sum(overview.status_counts.values()),
        chunks=overview.chunks,
        corpora=[CorpusOut(**asdict(c)) for c in overview.corpora],
        upload_max_bytes=settings.max_upload_bytes,
        upload_extensions=sorted(CONTENT_TYPES),
    )


@router.get("/benchmark", response_model=BenchmarkOut)
def read_benchmark(
    tenant: CurrentTenant,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> BenchmarkOut:
    slug = get_organization(db, tenant).slug
    dataset = settings.benchmark_datasets.get(slug)
    run = load_benchmark(Path(settings.benchmark_results_root), dataset) if dataset else None
    if run is None:
        return BenchmarkOut(available=False)
    return BenchmarkOut(
        available=True,
        run=run.run,
        run_at=run.run_at,
        split=run.split,
        git_commit=run.git_commit,
        git_dirty=run.git_dirty,
        corpus_documents=run.corpus_documents,
        corpus_chunks=run.corpus_chunks,
        methods=[MethodResultOut(**asdict(m)) for m in run.methods],
    )
