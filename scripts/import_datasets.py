"""Register benchmark corpus documents for indexing, then let the worker index them.

    uv run --group data python -m scripts.import_datasets ibm --sample smoke      # 50 docs (M2)
    uv run --group data python -m scripts.import_datasets ibm --sample all        # 1,144 docs (M6)
    uv run --group data python -m scripts.import_datasets wix --sample bench      # 500 docs (M6)
    uv run python -m backend.workers.ingest --until-empty                         # index them

* Datasets are loaded at a PINNED revision, so the corpus is reproducible.
* Only corpus documents are imported. QA questions, answers and gold labels never enter the
  searchable corpus; the benchmark (M6) loads them separately at the same revision.
* Re-running is safe: unchanged documents are skipped (content-hash dedup).
* Writes a manifest of exactly what was imported to evaluation/manifests/.

IBM smoke selection (deterministic): the gold documents of the 45 TRAIN questions (tuning set),
filled up to the requested size with a seeded random sample of other documents. Test-question
gold documents are not deliberately included, so nothing about the held-out set shapes the subset.

Wix bench selection (M6, deterministic): WixQA has no test split, so 50 expert-written questions
are drawn with a seed and fixed ONCE as 20 dev (tuning) + 30 test (final numbers) in
evaluation/manifests/wix_questions.json. The corpus is their gold articles plus seeded distractor
articles up to --size (500). The question manifest is the source of truth for the benchmark.
"""

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from datasets import load_dataset
from sqlalchemy import select

from backend.config import get_settings
from backend.database.models import Organization
from backend.database.session import get_sessionmaker
from backend.ingestion.registration import register_source
from backend.ingestion.storage import make_storage

MANIFEST_DIR = Path("evaluation/manifests")
WIX_QUESTIONS = MANIFEST_DIR / "wix_questions.json"
GOLD_ID = re.compile(r"[0-9A-F]{40}")
WIX_QUESTION_COUNT, WIX_DEV_COUNT = 50, 20
_TEMPLATE_TITLE = re.compile(r"\{\{.*?\}\}")
_FIRST_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def clean_title(title: str, markdown: str) -> str:
    """Some IBM rows have an unrendered template as title ("{{ document.title.text }}"); use the
    document's first Markdown heading instead (found in M3)."""
    if title.strip() and not _TEMPLATE_TITLE.search(title):
        return title.strip()
    match = _FIRST_HEADING.search(markdown)
    return match.group(1).replace("\\", "").strip() if match else "Untitled"


@dataclass(frozen=True)
class CorpusDoc:
    source_id: str
    title: str
    url: str
    text: str
    ext: str


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    repo: str
    revision: str
    license: str
    org_slug: str


IBM = DatasetSpec(
    "ibm",
    "ibm-research/watsonxDocsQA",
    "f7da4b6d8a8c4609c49fda06af3bea29b6ef9be4",
    "apache-2.0",
    "ibm-demo",
)
WIX = DatasetSpec("wix", "Wix/WixQA", "d662dc42479c14e202eccd832f8c4b66a035c4cc", "mit", "wix-demo")


def load_ibm(sample: str, size: int, seed: int) -> tuple[list[CorpusDoc], dict[str, object]]:
    corpus = load_dataset(IBM.repo, "corpus", split="train", revision=IBM.revision)
    docs = {
        row["doc_id"]: CorpusDoc(
            row["doc_id"],
            clean_title(row["title"], row["md_document"]),
            row["url"],
            row["md_document"],
            ".md",
        )
        for row in corpus
    }
    if sample == "all":
        return list(docs.values()), {"rule": "all corpus documents"}
    train = load_dataset(IBM.repo, "question_answers", split="train", revision=IBM.revision)
    gold = sorted({i for r in train["correct_answer_document_ids"] for i in GOLD_ID.findall(r)})
    missing = [g for g in gold if g not in docs]
    if missing:
        raise SystemExit(f"gold documents missing from corpus: {missing}")
    others = sorted(set(docs) - set(gold))
    fill = random.Random(seed).sample(  # noqa: S311 (reproducible sampling, not crypto)
        others, max(0, size - len(gold))
    )
    chosen = gold + sorted(fill)
    rule = {
        "rule": "gold docs of train questions + seeded random fill",
        "train_gold_docs": len(gold),
        "random_fill": len(fill),
        "seed": seed,
    }
    return [docs[i] for i in chosen], rule


def select_wix_questions(seed: int, corpus_ids: set[str]) -> tuple[dict[str, object], set[str]]:
    """50 seeded expert questions whose gold articles are all in the corpus: 20 dev, 30 test.
    Returns the question manifest and the union of their gold article IDs."""
    expert = load_dataset(WIX.repo, "wixqa_expertwritten", split="train", revision=WIX.revision)
    usable = [
        i for i, r in enumerate(expert) if r["article_ids"] and set(r["article_ids"]) <= corpus_ids
    ]
    chosen = random.Random(seed).sample(usable, WIX_QUESTION_COUNT)  # noqa: S311 (reproducible)

    def entry(i: int) -> dict[str, object]:
        row = expert[i]
        return {
            "id": f"wix-expert-{i}",
            "row": i,
            "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
            "gold_ids": list(row["article_ids"]),
        }

    manifest = {
        "dataset": WIX.repo,
        "config": "wixqa_expertwritten",
        "revision": WIX.revision,
        "seed": seed,
        "usable_questions": len(usable),
        "dev": [entry(i) for i in chosen[:WIX_DEV_COUNT]],
        "test": [entry(i) for i in chosen[WIX_DEV_COUNT:]],
    }
    gold = {g for i in chosen for g in expert[i]["article_ids"]}
    return manifest, gold


def load_wix(sample: str, size: int, seed: int) -> tuple[list[CorpusDoc], dict[str, object]]:
    corpus = load_dataset(WIX.repo, "wix_kb_corpus", split="train", revision=WIX.revision)
    docs = {
        r["id"]: CorpusDoc(r["id"], r["title"], r["url"], r["contents"], ".txt")
        for r in corpus
        if r["contents"]
    }
    if sample == "all":
        return list(docs.values()), {"rule": "all corpus documents"}
    if sample == "bench":
        questions, gold_ids = select_wix_questions(seed, set(docs))
        gold = sorted(gold_ids)
        others = sorted(set(docs) - set(gold))
        fill = random.Random(seed).sample(  # noqa: S311 (reproducible sampling, not crypto)
            others, max(0, size - len(gold))
        )
        WIX_QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
        WIX_QUESTIONS.write_text(json.dumps(questions, indent=1))
        chosen = gold + sorted(fill)
        return [docs[i] for i in chosen], {
            "rule": "gold articles of 50 seeded expert questions (20 dev / 30 test, see "
            "wix_questions.json) + seeded distractors",
            "gold_docs": len(gold),
            "distractors": len(fill),
            "seed": seed,
        }
    chosen_docs = sorted(
        random.Random(seed).sample(  # noqa: S311 (reproducible sampling, not crypto)
            list(docs.values()), min(size, len(docs))
        ),
        key=lambda d: d.source_id,
    )
    return chosen_docs, {"rule": "seeded random sample", "seed": seed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Register dataset documents for indexing")
    parser.add_argument("dataset", choices=["ibm", "wix"])
    parser.add_argument("--sample", choices=["smoke", "bench", "all"], default="smoke")
    parser.add_argument("--size", type=int, default=None, help="sample size (smoke 50, bench 500)")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    spec = IBM if args.dataset == "ibm" else WIX
    loader = load_ibm if spec is IBM else load_wix
    size = args.size or (500 if args.sample == "bench" else 50)
    if spec is IBM and args.sample == "bench":
        raise SystemExit("ibm uses --sample all for the benchmark")
    docs, selection = loader(args.sample, size, args.seed)

    settings = get_settings()
    storage = make_storage(settings)
    imported_at = datetime.now(UTC).isoformat(timespec="seconds")
    created = skipped = 0
    with get_sessionmaker()() as db:
        org = db.scalars(
            select(Organization).where(Organization.slug == spec.org_slug)
        ).one_or_none()
        if org is None:
            raise SystemExit(
                f"organization {spec.org_slug!r} not found; run scripts.seed_demo first"
            )
        for doc in docs:
            reg = register_source(
                db,
                storage,
                organization_id=org.id,
                source_id=doc.source_id,
                title=doc.title,
                data=doc.text.encode("utf-8"),
                ext=doc.ext,
                max_attempts=settings.job_max_attempts,
                source_url=doc.url,
                metadata={
                    "origin": "dataset",
                    "dataset": spec.repo,
                    "revision": spec.revision,
                    "license": spec.license,
                    "imported_at": imported_at,
                },
            )
            skipped += reg.deduplicated
            created += not reg.deduplicated
        db.commit()

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = MANIFEST_DIR / f"{spec.key}_{args.sample}_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": spec.repo,
                "revision": spec.revision,
                "license": spec.license,
                "organization": spec.org_slug,
                "sample": args.sample,
                "selection": selection,
                "document_count": len(docs),
                "imported_at": imported_at,
                "source_ids": sorted(d.source_id for d in docs),
            },
            indent=2,
        )
    )
    print(f"{spec.repo}@{spec.revision[:8]}: {created} queued, {skipped} unchanged (skipped)")
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
