"""M3 criterion 2 with the REAL bge-small model (no fakes): what each method is good at.

* An exact identifier is found by keyword search.
* A paraphrase that shares no content words with the passage is missed by keyword search (FTS
  requires every query term) and found by semantic search. Hybrid keeps it on top.
"""

import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.config import Settings
from backend.database.models import Chunk, Document, Role
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.tokens import BgeTokenCounter
from backend.retrieval.service import Method, RankedChunk, retrieve
from tests.conftest import MakeChunk, MakeOrg

PASSAGES = {
    "error": "Error WML_DEPLOY_4021 is returned when the deployment space has reached its limit "
    "of 10 online deployments. Delete unused deployments to free capacity.",
    "delete": "To remove a deployment, open the deployment space, select the deployment and "
    "click Delete. Assets in the space are not affected.",
    "projects": "Watson Studio projects let you collaborate on notebooks, data assets and models.",
    "jobs": "You can schedule a notebook to run as a job at a fixed interval.",
    "billing": "Billing is based on capacity unit hours consumed by each service plan.",
    "client": "Python client: install ibm-watsonx-ai with pip and authenticate with an API key.",
}
Corpus = tuple[TenantContext, dict[str, Chunk]]
PARAPHRASE = "How can I take down a model I published so it stops answering requests?"


@pytest.fixture(scope="module")
def model_dir(settings: Settings) -> Path:
    return ensure_model_files(settings.model_dir, settings.embedding_model_revision)


@pytest.fixture(scope="module")
def embedder(model_dir: Path) -> BgeEmbeddings:
    return BgeEmbeddings(model_dir)


@pytest.fixture
def corpus(
    make_org: MakeOrg,
    make_document: Callable[..., Document],
    make_chunk: MakeChunk,
    embedder: BgeEmbeddings,
) -> Corpus:
    org = make_org("quality")
    doc = make_document(org, source_id="wml-guide", title="Deploying models")
    chunks = {name: make_chunk(doc, text, embedder=embedder) for name, text in PASSAGES.items()}
    return TenantContext(uuid.uuid4(), org.id, Role.MEMBER), chunks


def ids(result_chunks: list[RankedChunk]) -> list[uuid.UUID]:
    return [r.hit.chunk_id for r in result_chunks]


def run(
    db: Session,
    tenant: TenantContext,
    query: str,
    method: Method,
    embedder: BgeEmbeddings,
    model_dir: Path,
) -> list[RankedChunk]:
    counter = BgeTokenCounter(model_dir)
    return retrieve(
        db, tenant, query, method=method, top_k=5, embedder=embedder, count_tokens=counter.count
    ).results


def test_exact_identifier_is_found_by_keyword(
    db: Session, corpus: Corpus, embedder: BgeEmbeddings, model_dir: Path
) -> None:
    tenant, chunks = corpus
    results = run(db, tenant, "WML_DEPLOY_4021", Method.KEYWORD, embedder, model_dir)
    assert ids(results) == [chunks["error"].id]


def test_paraphrase_is_found_by_semantic_and_missed_by_keyword(
    db: Session, corpus: Corpus, embedder: BgeEmbeddings, model_dir: Path
) -> None:
    tenant, chunks = corpus
    assert run(db, tenant, PARAPHRASE, Method.KEYWORD, embedder, model_dir) == []

    semantic = run(db, tenant, PARAPHRASE, Method.SEMANTIC, embedder, model_dir)
    assert semantic[0].hit.chunk_id == chunks["delete"].id

    hybrid = run(db, tenant, PARAPHRASE, Method.HYBRID, embedder, model_dir)
    assert hybrid[0].hit.chunk_id == chunks["delete"].id
    assert (hybrid[0].keyword_rank, hybrid[0].semantic_rank) == (None, 1)
