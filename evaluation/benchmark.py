"""Retrieval benchmark (M6): keyword vs semantic vs hybrid, document-level metrics, latency.

    uv run --group data python -m evaluation.benchmark                 # test splits (final)
    uv run --group data python -m evaluation.benchmark --split tuning  # IBM train / Wix dev

Protocol (MVP_PLAN section 5):
* same corpus snapshot, same workspace, same depth for every method; one question at a time;
* the search returns chunks; they are collapsed to documents (evaluation.metrics.doc_ranking)
  before scoring Recall@5/@10, MRR@10, nDCG@10 against the gold documents;
* before anything is scored, EVERY gold document must be indexed in the workspace, otherwise the
  run stops (a missing gold document would silently lower every method's score);
* latency = the service's measured total per query (query embedding included for semantic and
  hybrid), after one untimed warm-up query per method; P50/P95 by nearest rank;
* the test splits are for final numbers only: nothing in the code tunes on them.

Writes evaluation/results/<run>/: per_query.jsonl, per_query.csv, summary.json, summary.md,
config.json, corpus.json, machine.json. No LLM is called.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.embeddings import Embeddings
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.auth.deps import TenantContext
from backend.config import Settings, get_settings
from backend.database.models import Chunk, Document, Organization, Role
from backend.database.session import get_sessionmaker
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.tokens import BgeTokenCounter
from backend.retrieval.service import Method, retrieve
from backend.services.documents import indexed_source_ids
from evaluation.metrics import (
    bootstrap_ci,
    doc_ranking,
    mean,
    mrr_at,
    ndcg_at,
    percentile,
    recall_at,
)
from evaluation.questions import (
    TEST_SPLITS,
    TUNING_SPLITS,
    WORKSPACES,
    Dataset,
    Question,
    load_questions,
)

RESULTS_DIR = Path("evaluation/results")
DEPTH = 40  # chunks requested per query: every candidate (20 per list, up to 40 fused)
METRICS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")


@dataclass(frozen=True)
class QueryResult:
    dataset: str
    split: str
    question_id: str
    method: str
    scores: dict[str, float]
    first_gold_rank: int | None  # document rank of the first gold document, if retrieved
    top_documents: list[str]  # the first 10 documents
    gold: list[str]
    total_ms: float
    embed_ms: float | None


def tenant_for(db: Session, slug: str) -> TenantContext:
    """The benchmark acts as a member of the workspace it measures (system actor)."""
    org_id = db.scalars(select(Organization.id).where(Organization.slug == slug)).one()
    return TenantContext(uuid.uuid4(), org_id, Role.MEMBER)


def missing_gold(db: Session, tenant: TenantContext, questions: list[Question]) -> list[str]:
    gold = sorted({g for q in questions for g in q.gold_ids})
    return sorted(set(gold) - indexed_source_ids(db, tenant, gold))


def score(ranked_docs: list[str], gold: tuple[str, ...]) -> dict[str, float]:
    return {
        "recall@5": recall_at(ranked_docs, gold, 5),
        "recall@10": recall_at(ranked_docs, gold, 10),
        "mrr@10": mrr_at(ranked_docs, gold, 10),
        "ndcg@10": ndcg_at(ranked_docs, gold, 10),
    }


def run_question(
    db: Session,
    tenant: TenantContext,
    question: Question,
    method: Method,
    embedder: Embeddings,
    count_tokens: Callable[[str], int],
    settings: Settings,
) -> QueryResult:
    result = retrieve(
        db,
        tenant,
        question.text,
        method=method,
        top_k=DEPTH,
        embedder=embedder,
        count_tokens=count_tokens,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
    )
    ranked = doc_ranking([r.hit.source_id for r in result.results])
    first = next((i for i, d in enumerate(ranked, start=1) if d in question.gold_ids), None)
    return QueryResult(
        dataset=question.dataset,
        split=question.split,
        question_id=question.id,
        method=method.value,
        scores=score(ranked, question.gold_ids),
        first_gold_rank=first,
        top_documents=ranked[:10],
        gold=list(question.gold_ids),
        total_ms=result.timings.total_ms,
        embed_ms=result.timings.embed_ms,
    )


@dataclass(frozen=True)
class MethodSummary:
    dataset: str
    split: str
    method: str
    n: int
    means: dict[str, float]
    ci95: dict[str, tuple[float, float]]  # bootstrap interval of each mean
    latency_p50_ms: float
    latency_p95_ms: float
    embed_p50_ms: float | None


def summarize(results: list[QueryResult]) -> list[MethodSummary]:
    summaries = []
    for dataset, split, method in sorted({(r.dataset, r.split, r.method) for r in results}):
        subset = [r for r in results if (r.dataset, r.split, r.method) == (dataset, split, method)]
        values = {m: [r.scores[m] for r in subset] for m in METRICS}
        latencies = [r.total_ms for r in subset]
        embeds = [r.embed_ms for r in subset if r.embed_ms is not None]
        summaries.append(
            MethodSummary(
                dataset=dataset,
                split=split,
                method=method,
                n=len(subset),
                means={m: round(mean(v), 4) for m, v in values.items()},
                ci95={
                    m: (round(lo, 4), round(hi, 4))
                    for m, (lo, hi) in ((m, bootstrap_ci(v)) for m, v in values.items())
                },
                latency_p50_ms=round(percentile(latencies, 50), 1),
                latency_p95_ms=round(percentile(latencies, 95), 1),
                embed_p50_ms=round(percentile(embeds, 50), 1) if embeds else None,
            )
        )
    return summaries


def summary_markdown(summaries: list[MethodSummary]) -> str:
    header = "| Dataset | Split | Method | n | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | P50 ms |"
    lines = [header + " P95 ms |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in summaries:
        cells = [
            f"{row.means[m]:.3f} [{row.ci95[m][0]:.2f}, {row.ci95[m][1]:.2f}]" for m in METRICS
        ]
        lines.append(
            f"| {row.dataset} | {row.split} | {row.method} | {row.n} | "
            + " | ".join(cells)
            + f" | {row.latency_p50_ms} | {row.latency_p95_ms} |"
        )
    return "\n".join(lines) + "\n\n[brackets] = bootstrap 95% interval of the mean.\n"


def corpus_snapshot(db: Session, tenant: TenantContext) -> dict[str, object]:
    org = tenant.organization_id
    docs = db.execute(
        select(Document.source_id, Document.content_hash)
        .where(Document.organization_id == org)
        .order_by(Document.source_id)
    ).all()
    chunks = db.scalar(select(func.count()).select_from(Chunk).where(Chunk.organization_id == org))
    fingerprint = hashlib.sha256("\n".join(f"{s} {h}" for s, h in docs).encode()).hexdigest()
    return {"documents": len(docs), "chunks": chunks, "fingerprint_sha256": fingerprint}


def machine() -> dict[str, object]:
    mem_kb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        first = meminfo.read_text().splitlines()[0]  # "MemTotal:  16000000 kB"
        mem_kb = int(first.split()[1])
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "memory_gib": round(mem_kb / 1024 / 1024, 1) if mem_kb else None,
        "python": platform.python_version(),
        "conditions": "single process, sequential queries, warm model (1 untimed query per method)",
    }


def git_state() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603 (fixed arguments, no shell)
            ["git", *args],  # noqa: S607 (git from PATH, as in every dev command)
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def write_outputs(
    out: Path,
    results: list[QueryResult],
    summary: list[MethodSummary],
    meta: Mapping[str, object],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_query.jsonl").open("w") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r)) + "\n")
    with (out / "per_query.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "dataset",
                "split",
                "question_id",
                "method",
                *METRICS,
                "first_gold_rank",
                "total_ms",
                "embed_ms",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.dataset,
                    r.split,
                    r.question_id,
                    r.method,
                    *(f"{r.scores[m]:.4f}" for m in METRICS),
                    r.first_gold_rank or "",
                    f"{r.total_ms:.1f}",
                    "" if r.embed_ms is None else f"{r.embed_ms:.1f}",
                ]
            )
    (out / "summary.json").write_text(json.dumps([asdict(row) for row in summary], indent=1))
    for name in ("config", "corpus", "machine"):
        (out / f"{name}.json").write_text(json.dumps(meta[name], indent=1))
    (out / "summary.md").write_text(summary_markdown(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval benchmark (no LLM)")
    parser.add_argument("--datasets", nargs="+", choices=["ibm", "wix"], default=["ibm", "wix"])
    parser.add_argument("--split", choices=["test", "tuning"], default="test")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    model_dir = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    embedder = BgeEmbeddings(model_dir, dim=settings.embedding_dim)
    counter = BgeTokenCounter(model_dir)
    splits = TEST_SPLITS if args.split == "test" else TUNING_SPLITS
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or RESULTS_DIR / f"benchmark-{args.split}-{run_id}"

    results: list[QueryResult] = []
    corpus: dict[str, object] = {}
    with get_sessionmaker()() as db:
        for dataset in args.datasets:
            ds: Dataset = dataset
            questions = load_questions(ds, splits[ds])
            tenant = tenant_for(db, WORKSPACES[ds])
            missing = missing_gold(db, tenant, questions)
            if missing:
                raise SystemExit(
                    f"{dataset}: {len(missing)} gold documents not indexed: {missing[:5]}"
                )
            print(f"{dataset}/{splits[ds]}: {len(questions)} questions, all gold documents indexed")
            corpus[dataset] = corpus_snapshot(db, tenant)
            for method in Method:
                retrieve(
                    db,
                    tenant,
                    "warm-up query",
                    method=method,
                    top_k=5,
                    embedder=embedder,
                    count_tokens=counter.count,
                )  # untimed: loads the model, warms caches
                for question in questions:
                    results.append(
                        run_question(
                            db, tenant, question, method, embedder, counter.count, settings
                        )
                    )

    summary = summarize(results)
    meta = {
        "config": {
            "split": args.split,
            "splits": {d: splits[d] for d in args.datasets},
            "database": settings.postgres_db,
            "embedding_model": settings.embedding_model,
            "embedding_revision": settings.embedding_model_revision,
            "chunk_tokens": settings.chunk_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "candidates_per_method": settings.retrieval_candidates,
            "rrf_k": settings.rrf_k,
            "depth_chunks": DEPTH,
            "git": git_state(),
            "run_at": run_id,
        },
        "corpus": corpus,
        "machine": machine(),
    }
    write_outputs(out, results, summary, meta)
    print((out / "summary.md").read_text())
    print(f"results: {out}")


if __name__ == "__main__":
    main()
