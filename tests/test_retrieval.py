"""Retrieval service against real Postgres (FTS + pgvector), with fake embeddings.

Covers M3 criteria 3 (canary test per mode) and 4 (timings are measured), plus keyword and
semantic behaviour. Criterion 2 with the real model is in test_retrieval_quality.py.
"""

import time
import uuid
from collections.abc import Callable

import pytest
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.database.models import Document, Organization, Role
from backend.retrieval import keyword, semantic
from backend.retrieval.service import Method, QueryTooLongError, RetrievalResult, retrieve
from tests.conftest import MakeChunk, MakeOrg
from tests.fakes import FakeEmbeddings

MakeDocument = Callable[..., Document]
CANARY = "CANARY-ZX81 quarterly merger codename bluebird"


def tenant_of(org: Organization) -> TenantContext:
    return TenantContext(user_id=uuid.uuid4(), organization_id=org.id, role=Role.MEMBER)


def words_count(text: str) -> int:
    return len(text.split())


def run(
    db: Session,
    org: Organization,
    query: str,
    method: Method,
    *,
    top_k: int = 5,
    embedder: FakeEmbeddings | None = None,
) -> RetrievalResult:
    return retrieve(
        db,
        tenant_of(org),
        query,
        method=method,
        top_k=top_k,
        embedder=embedder or FakeEmbeddings(),
        count_tokens=words_count,
    )


@pytest.fixture
def org(make_org: MakeOrg) -> Organization:
    return make_org("retrieval")


@pytest.fixture
def doc(org: Organization, make_document: MakeDocument) -> Document:
    return make_document(org, source_id="guide", title="Deployment guide")


# ---------- keyword ----------


def test_keyword_finds_an_exact_identifier(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    target = make_chunk(doc, "Error WML_DEPLOY_4021 means the deployment space is full.")
    make_chunk(doc, "Deployment spaces hold models and their deployments.")
    hits = keyword.search(db, tenant_of(org), "WML_DEPLOY_4021", limit=20)
    assert [h.chunk_id for h in hits] == [target.id]


def test_keyword_stems_english(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    target = make_chunk(doc, "The deployment of a model takes a few minutes.")
    hits = keyword.search(db, tenant_of(org), "deploying models", limit=20)
    assert [h.chunk_id for h in hits] == [target.id]


@pytest.mark.parametrize("query", ["-verbose", "installer -verbose"])
def test_keyword_single_dash_flag_is_not_an_exclusion(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk, query: str
) -> None:
    # websearch syntax would read "-verbose" as "NOT verbose" and return only the OTHER chunk.
    flag = make_chunk(doc, "Run the installer with -verbose to see every step.")
    make_chunk(doc, "The installer copies files.")
    hits = keyword.search(db, tenant_of(org), query, limit=20)
    assert hits[0].chunk_id == flag.id
    assert len(hits) == 1 or "verbose" not in hits[1].text


def test_keyword_matches_english_stopwords_through_the_simple_config(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    # "all" is an English stopword: fts_english can't find it, fts_simple can.
    flag = make_chunk(doc, "Run cpdctl export --all to export every asset.")
    make_chunk(doc, "Deployment spaces hold models.")
    hits = keyword.search(db, tenant_of(org), "--all", limit=20)
    assert [h.chunk_id for h in hits] == [flag.id]


def test_keyword_ranks_double_matches_first(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    once = make_chunk(doc, "Notebooks can be scheduled as jobs.")
    twice = make_chunk(doc, "Schedule a notebook job, then check the notebook job history.")
    hits = keyword.search(db, tenant_of(org), "notebook job", limit=20)
    assert [h.chunk_id for h in hits] == [twice.id, once.id]
    assert hits[0].score > hits[1].score


@pytest.mark.parametrize("query", ["--", "   ", "the of and"])
def test_keyword_returns_nothing_for_empty_or_stopword_queries(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk, query: str
) -> None:
    make_chunk(doc, "Deployment spaces hold models.")
    assert keyword.search(db, tenant_of(org), query, limit=20) == []


def test_to_search_text_only_strips_leading_dashes() -> None:
    assert keyword.to_search_text("cpdctl --all -f") == "cpdctl all f"
    assert keyword.to_search_text("ibm-watsonx-ai") == "ibm-watsonx-ai"
    assert keyword.to_search_text('"exact phrase" or other') == '"exact phrase" or other'


# ---------- semantic ----------


def test_semantic_orders_by_cosine_similarity(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    best = make_chunk(doc, "rotate api keys regularly")
    middle = make_chunk(doc, "rotate the storage volume")
    far = make_chunk(doc, "billing plans and invoices")
    vector = FakeEmbeddings().embed_query("rotate api keys")
    hits = semantic.search(db, tenant_of(org), vector, limit=20)
    assert [h.chunk_id for h in hits] == [best.id, middle.id, far.id]
    assert hits[0].score == pytest.approx(0.866, abs=1e-3)  # 3 shared words of 4: 3/sqrt(12)
    assert hits[0].score > hits[1].score > hits[2].score


def test_semantic_rejects_wrong_dimension(db: Session, org: Organization) -> None:
    with pytest.raises(ValueError, match="dims"):
        semantic.search(db, tenant_of(org), [0.1, 0.2], limit=5)


def test_semantic_respects_limit(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    for i in range(5):
        make_chunk(doc, f"chunk number {i}")
    vector = FakeEmbeddings().embed_query("chunk")
    assert len(semantic.search(db, tenant_of(org), vector, limit=3)) == 3


# ---------- hybrid ----------


def test_hybrid_fuses_both_lists(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    both = make_chunk(doc, "reset password for the service account")
    semantic_only = make_chunk(doc, "password policy for users")
    result = run(db, org, "reset password", Method.HYBRID)

    first = result.results[0]
    assert first.hit.chunk_id == both.id
    assert (first.keyword_rank, first.semantic_rank) == (1, 1)
    assert first.score == pytest.approx(2 / 61)
    second = result.results[1]
    assert second.hit.chunk_id == semantic_only.id
    assert (second.keyword_rank, second.semantic_rank) == (None, 2)  # missing list adds 0
    assert second.score == pytest.approx(1 / 62)
    assert [r.rank for r in result.results] == [1, 2]


def test_hybrid_returns_top_k_unique_chunks(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    for i in range(8):
        make_chunk(doc, f"export project assets step {i}")
    result = run(db, org, "export project assets", Method.HYBRID, top_k=5)
    ids = [r.hit.chunk_id for r in result.results]
    assert len(ids) == 5 and len(set(ids)) == 5


# ---------- tenant isolation: one canary test per mode (criterion 3) ----------


@pytest.mark.parametrize("method", list(Method))
def test_every_mode_is_tenant_filtered(
    db: Session,
    make_org: MakeOrg,
    make_document: MakeDocument,
    make_chunk: MakeChunk,
    method: Method,
) -> None:
    org_a, org_b = make_org("tenant-a"), make_org("tenant-b")
    canary = make_chunk(make_document(org_a, title="Secret"), CANARY)
    other = make_chunk(make_document(org_b, title="Public"), "quarterly report codename list")

    # Positive control: the canary is the top hit for its own tenant in this mode...
    own = run(db, org_a, CANARY, method)
    assert own.results[0].hit.chunk_id == canary.id

    # ...but tenant B never sees it, although it is the best match for the query.
    seen = run(db, org_b, CANARY, method)
    seen_ids = {r.hit.chunk_id for r in seen.results}
    assert canary.id not in seen_ids
    assert all("CANARY" not in r.hit.text for r in seen.results)
    if method is not Method.KEYWORD:  # semantic always returns nearest neighbours
        assert seen_ids == {other.id}


# ---------- query length and timings (criterion 4) ----------


@pytest.mark.parametrize("method", [Method.SEMANTIC, Method.HYBRID])
def test_too_long_query_is_rejected_not_truncated(
    db: Session, org: Organization, method: Method
) -> None:
    with pytest.raises(QueryTooLongError):
        run(db, org, "word " * 600, method)


def test_keyword_mode_accepts_long_queries_and_never_embeds(db: Session, org: Organization) -> None:
    embedder = CountingQueryEmbeddings()
    result = run(db, org, "word " * 600, Method.KEYWORD, embedder=embedder)
    assert result.results == []
    assert embedder.query_calls == 0
    assert result.timings.embed_ms is None and result.timings.semantic_ms is None


class CountingQueryEmbeddings(FakeEmbeddings):
    def __init__(self, delay: float = 0.0) -> None:
        super().__init__()
        self.delay = delay
        self.query_calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        time.sleep(self.delay)
        return super().embed_query(text)


def test_timings_are_measured(
    db: Session, org: Organization, doc: Document, make_chunk: MakeChunk
) -> None:
    make_chunk(doc, "rotate api keys")
    slow = run(db, org, "rotate keys", Method.HYBRID, embedder=CountingQueryEmbeddings(0.08))
    fast = run(db, org, "rotate keys", Method.HYBRID, embedder=CountingQueryEmbeddings(0.0))

    t = slow.timings
    assert t.embed_ms is not None and t.embed_ms >= 80  # the 80 ms sleep is visible
    assert fast.timings.embed_ms is not None and fast.timings.embed_ms < 80
    assert t.keyword_ms is not None and t.keyword_ms > 0
    assert t.semantic_ms is not None and t.semantic_ms > 0
    assert t.fusion_ms is not None and t.fusion_ms > 0
    assert t.total_ms >= t.embed_ms + t.keyword_ms + t.semantic_ms + t.fusion_ms
