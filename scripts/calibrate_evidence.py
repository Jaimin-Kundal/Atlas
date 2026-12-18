"""Calibrate the evidence threshold (evidence_min_similarity) on IBM TRAIN questions only.

    uv run --group data python -m scripts.calibrate_evidence

For each question, runs the real hybrid retrieval (bge-small, top 5) in the ibm-demo workspace
and records what the evidence policy sees: was any context chunk a keyword match, and the best
cosine similarity. Then, for each candidate threshold, it reports how many train questions would
be wrongly abstained on and how many off-topic questions would be correctly abstained on.

* Answerable set: the 45 IBM train questions (their gold documents are all in the smoke corpus).
  The 30 TEST questions are never loaded here, so nothing is tuned on them (M6 rule).
* Unanswerable set: OFF_TOPIC below, hand-written questions with nothing to do with the corpus.
  They are synthetic and labelled as such in the output.
No LLM is called. Writes evaluation/results/evidence_calibration.json.
"""

import json
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from datasets import load_dataset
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
from scripts.import_datasets import GOLD_ID, IBM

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
THRESHOLDS = [round(0.40 + 0.01 * i, 2) for i in range(41)]  # 0.40 .. 0.80
OUTPUT = Path("evaluation/results/evidence_calibration.json")


def main() -> None:
    settings = get_settings()
    model_dir = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    embedder = BgeEmbeddings(model_dir)
    counter = BgeTokenCounter(model_dir)
    train = load_dataset(IBM.repo, "question_answers", split="train", revision=IBM.revision)

    rows = []
    with get_sessionmaker()() as db:
        org_id = db.scalars(select(Organization.id).where(Organization.slug == IBM.org_slug)).one()
        tenant = TenantContext(uuid.uuid4(), org_id, Role.MEMBER)  # system actor (script)

        def observe(question: str, kind: str, gold: list[str]) -> None:
            result = retrieve(
                db,
                tenant,
                question,
                method=Method.HYBRID,
                top_k=5,
                embedder=embedder,
                count_tokens=counter.count,
                candidates=settings.retrieval_candidates,
                rrf_k=settings.rrf_k,
            )
            context = result.results
            decision = check_evidence(context, min_similarity=2.0)  # 2.0: similarity never passes
            rows.append(
                {
                    "kind": kind,
                    "question": question,
                    "keyword_match": decision.reason == "keyword_match",
                    "best_similarity": decision.best_similarity,
                    "gold_in_top5": bool(set(gold) & {c.hit.source_id for c in context})
                    if gold
                    else None,
                }
            )

        for row in train:
            observe(row["question"], "train", GOLD_ID.findall(row["correct_answer_document_ids"]))
        for question in OFF_TOPIC:
            observe(question, "off_topic_synthetic", [])

    def passes(row: dict[str, object], threshold: float) -> bool:
        best = row["best_similarity"]
        return bool(row["keyword_match"]) or (isinstance(best, float) and best >= threshold)

    train_rows = [r for r in rows if r["kind"] == "train"]
    off_rows = [r for r in rows if r["kind"] != "train"]
    table = [
        {
            "threshold": t,
            "train_wrongly_abstained": sum(not passes(r, t) for r in train_rows),
            "off_topic_abstained": sum(not passes(r, t) for r in off_rows),
        }
        for t in THRESHOLDS
    ]

    print(f"train questions: {len(train_rows)}, off-topic: {len(off_rows)}")
    print(f"train keyword matches: {sum(bool(r['keyword_match']) for r in train_rows)}")
    print(f"off-topic keyword matches: {sum(bool(r['keyword_match']) for r in off_rows)}")
    print(f"train gold doc in hybrid top 5: {sum(bool(r['gold_in_top5']) for r in train_rows)}")
    for kind, subset in (("train", train_rows), ("off-topic", off_rows)):
        sims = sorted(
            r["best_similarity"] for r in subset if isinstance(r["best_similarity"], float)
        )
        print(
            f"{kind} best similarity: min {sims[0]:.3f}  median {sims[len(sims) // 2]:.3f}  "
            f"max {sims[-1]:.3f}"
        )
    print("\nthreshold  train_wrongly_abstained  off_topic_abstained")
    for line in table:
        print(
            f"  {line['threshold']:.2f}     {line['train_wrongly_abstained']:>3}/{len(train_rows)}"
            f"                   {line['off_topic_abstained']:>3}/{len(off_rows)}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(
            {
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "dataset": IBM.repo,
                "revision": IBM.revision,
                "split": "train (test split not loaded)",
                "workspace": IBM.org_slug,
                "retrieval": {
                    "method": "hybrid",
                    "top_k": 5,
                    "candidates": settings.retrieval_candidates,
                },
                "embedding_model": settings.embedding_model,
                "embedding_revision": settings.embedding_model_revision,
                "machine": platform.platform(),
                "rows": rows,
                "thresholds": table,
            },
            indent=1,
        )
    )
    print(f"\nwrote {OUTPUT}")


if __name__ == "__main__":
    main()
