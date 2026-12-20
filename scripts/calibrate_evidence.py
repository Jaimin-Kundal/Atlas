"""Calibrate the evidence threshold (evidence_min_similarity) on TUNING questions only.

    uv run --group data python -m scripts.calibrate_evidence                      # dev database
    POSTGRES_DB=atlas_bench uv run --group data python -m scripts.calibrate_evidence  # full corpus

For each question, runs the real hybrid retrieval (bge-small, top 5) in its workspace and
records what the evidence policy sees: was any context chunk a keyword match, and the best
cosine similarity. Then, per workspace and for each candidate threshold, it reports how many
tuning questions would be wrongly abstained on and how many off-topic questions would be
correctly abstained on.

* Answerable sets: IBM `train` (45) in ibm-demo and Wix `dev` (20) in wix-demo. Test questions
  are never loaded here, so nothing is tuned on them (M6 rule).
* Unanswerable set: OFF_TOPIC below, hand-written questions with nothing to do with either
  corpus, asked in each workspace. They are synthetic and labelled as such in the output.
No LLM is called. Writes evaluation/results/evidence_calibration_<database>.json.
"""

import argparse
import json
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from backend.auth.deps import TenantContext
from backend.config import get_settings
from backend.database.models import Organization, Role
from backend.database.session import get_sessionmaker
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.tokens import BgeTokenCounter
from backend.rag.evidence import check_evidence
from backend.retrieval.service import Method, retrieve
from evaluation.questions import TUNING_SPLITS, WORKSPACES, Dataset, load_questions

OFF_TOPIC = [
    "What is the boiling point of water at sea level?",
    "Who wrote Pride and Prejudice?",
    "How many players are on a football team?",
    "What is the capital of Australia?",
    "How do I bake sourdough bread?",
    "What year did the Berlin Wall fall?",
    "How tall is Mount Everest?",
    "What is the best way to train a puppy?",
    "Which planet has the most moons?",
    "How do I change a flat bicycle tire?",
    "What are the rules of chess castling?",
    "Who painted the Mona Lisa?",
    "How long should I boil an egg?",
    "What is the population of Tokyo?",
    "How do vaccines work?",
    "What is the plot of Hamlet?",
    "How do I knit a scarf?",
    "What causes the northern lights?",
    "Which wine goes well with salmon?",
    "How do I grow tomatoes on a balcony?",
]
THRESHOLDS = [round(0.40 + 0.01 * i, 2) for i in range(46)]  # 0.40 .. 0.85

Row = dict[str, object]


def passes(row: Row, threshold: float) -> bool:
    best = row["best_similarity"]
    return bool(row["keyword_match"]) or (isinstance(best, float) and best >= threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the evidence threshold (no LLM)")
    parser.add_argument("--datasets", nargs="+", choices=["ibm", "wix"], default=["ibm", "wix"])
    args = parser.parse_args()

    settings = get_settings()
    model_dir = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    embedder = BgeEmbeddings(model_dir)
    counter = BgeTokenCounter(model_dir)
    rows: list[Row] = []

    with get_sessionmaker()() as db:
        for name in args.datasets:
            dataset: Dataset = name
            slug = WORKSPACES[dataset]
            org_id = db.scalars(select(Organization.id).where(Organization.slug == slug)).one()
            tenant = TenantContext(uuid.uuid4(), org_id, Role.MEMBER)  # system actor (script)
            asked = [
                (q.text, "tuning", q.gold_ids)
                for q in load_questions(dataset, TUNING_SPLITS[dataset])
            ]
            asked += [(q, "off_topic_synthetic", ()) for q in OFF_TOPIC]
            for text, kind, gold in asked:
                context = retrieve(
                    db,
                    tenant,
                    text,
                    method=Method.HYBRID,
                    top_k=5,
                    embedder=embedder,
                    count_tokens=counter.count,
                    candidates=settings.retrieval_candidates,
                    rrf_k=settings.rrf_k,
                ).results
                decision = check_evidence(
                    context, min_similarity=2.0
                )  # 2.0: similarity never passes
                rows.append(
                    {
                        "dataset": dataset,
                        "kind": kind,
                        "question": text,
                        "keyword_match": decision.reason == "keyword_match",
                        "best_similarity": decision.best_similarity,
                        "gold_in_top5": bool(set(gold) & {c.hit.source_id for c in context})
                        if gold
                        else None,
                    }
                )

    tables: dict[str, list[dict[str, float | int]]] = {}
    for dataset in args.datasets:
        tuning = [r for r in rows if r["dataset"] == dataset and r["kind"] == "tuning"]
        off = [r for r in rows if r["dataset"] == dataset and r["kind"] != "tuning"]
        sims = sorted(
            r["best_similarity"] for r in tuning if isinstance(r["best_similarity"], float)
        )
        off_sims = sorted(
            r["best_similarity"] for r in off if isinstance(r["best_similarity"], float)
        )
        print(f"\n{dataset} ({WORKSPACES[dataset]}): {len(tuning)} tuning, {len(off)} off-topic")
        print(
            f"  tuning keyword matches: {sum(bool(r['keyword_match']) for r in tuning)}"
            f" | off-topic keyword matches: {sum(bool(r['keyword_match']) for r in off)}"
        )
        print(f"  tuning gold doc in hybrid top 5: {sum(bool(r['gold_in_top5']) for r in tuning)}")
        print(f"  tuning best similarity: min {sims[0]:.3f} median {sims[len(sims) // 2]:.3f}")
        off_median, off_max = off_sims[len(off_sims) // 2], off_sims[-1]
        print(f"  off-topic best similarity: median {off_median:.3f} max {off_max:.3f}")
        tables[dataset] = [
            {
                "threshold": t,
                "tuning_wrongly_abstained": sum(not passes(r, t) for r in tuning),
                "off_topic_abstained": sum(not passes(r, t) for r in off),
            }
            for t in THRESHOLDS
        ]
        print("  threshold  tuning_wrongly_abstained  off_topic_abstained")
        for line in tables[dataset]:
            wrong, caught = line["tuning_wrongly_abstained"], line["off_topic_abstained"]
            print(f"    {line['threshold']:.2f}  {wrong:>3}/{len(tuning)}  {caught:>3}/{len(off)}")

    output = Path(f"evaluation/results/evidence_calibration_{settings.postgres_db}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "database": settings.postgres_db,
                "splits": {d: TUNING_SPLITS[d] for d in args.datasets},
                "retrieval": {
                    "method": "hybrid",
                    "top_k": 5,
                    "candidates": settings.retrieval_candidates,
                },
                "embedding_model": settings.embedding_model,
                "embedding_revision": settings.embedding_model_revision,
                "machine": platform.platform(),
                "rows": rows,
                "thresholds": tables,
            },
            indent=1,
        )
    )
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
