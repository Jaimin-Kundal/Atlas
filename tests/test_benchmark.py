"""The benchmark's moving parts against real Postgres, fake embeddings (M6 criterion 2 and more)."""

import math
import uuid
from collections.abc import Callable

import pytest
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.config import Settings
from backend.database.models import Document, Organization, Role
from backend.retrieval.service import Method
from evaluation.benchmark import (
    QueryResult,
    missing_gold,
    run_question,
    summarize,
    summary_markdown,
)
from evaluation.questions import Question
from tests.conftest import MakeChunk, MakeOrg
from tests.fakes import FakeEmbeddings

MakeDocument = Callable[..., Document]


def tenant_of(org: Organization) -> TenantContext:
    return TenantContext(uuid.uuid4(), org.id, Role.MEMBER)


def question(gold: tuple[str, ...], text: str = "deploy a model") -> Question:
    return Question("q1", "ibm", "test", text, gold, "reference")


def test_gold_coverage_check_reports_missing_and_unindexed_documents(
    db: Session, make_org: MakeOrg, make_document: MakeDocument, make_chunk: MakeChunk
) -> None:
    org, other = make_org("bench"), make_org("other")
    make_chunk(make_document(org, source_id="indexed"), "text")
    make_document(org, source_id="no-chunks")  # registered but never indexed
    make_chunk(make_document(other, source_id="elsewhere"), "text")  # another workspace's
    questions = [question(("indexed", "no-chunks")), question(("elsewhere", "absent"))]
    assert missing_gold(db, tenant_of(org), questions) == ["absent", "elsewhere", "no-chunks"]


def test_run_question_scores_documents_not_chunks(
    db: Session,
    make_org: MakeOrg,
    make_document: MakeDocument,
    make_chunk: MakeChunk,
    settings: Settings,
) -> None:
    org = make_org("bench")
    gold_doc = make_document(org, source_id="gold")
    other = make_document(org, source_id="other")
    # Fake vectors are bags of words: cosine("deploy a model", chunk) is 0.866 for the two
    # 4-word chunks (3 of 4 words shared) and 0.655 for the 7-word gold chunk.
    make_chunk(other, "deploy a model now")
    make_chunk(other, "deploy a model quickly")  # a 2nd chunk of the same document
    make_chunk(gold_doc, "deploy a model into a deployment space")

    result = run_question(
        db,
        tenant_of(org),
        question(("gold",)),
        Method.SEMANTIC,
        FakeEmbeddings(),
        lambda text: len(text.split()),
        settings,
    )
    # Chunks rank other, other, gold; as documents: other (1), gold (2).
    assert result.top_documents == ["other", "gold"]
    assert result.first_gold_rank == 2
    assert result.scores == {
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr@10": 0.5,
        "ndcg@10": pytest.approx(1 / math.log2(3)),
    }
    assert result.total_ms > 0 and result.embed_ms is not None


def test_summary_groups_by_dataset_split_and_method() -> None:
    def r(method: str, recall: float, ms: float) -> QueryResult:
        scores = {"recall@5": recall, "recall@10": recall, "mrr@10": recall, "ndcg@10": recall}
        return QueryResult("ibm", "test", "q", method, scores, 1, ["d"], ["d"], ms, None)

    summary = summarize([r("hybrid", 1.0, 10), r("hybrid", 0.0, 30), r("keyword", 1.0, 5)])
    hybrid = next(s for s in summary if s.method == "hybrid")
    assert (hybrid.n, hybrid.means["recall@5"]) == (2, 0.5)
    assert (hybrid.latency_p50_ms, hybrid.latency_p95_ms) == (10.0, 30.0)
    table = summary_markdown(summary)
    assert "| ibm | test | hybrid | 2 | 0.500 [" in table
