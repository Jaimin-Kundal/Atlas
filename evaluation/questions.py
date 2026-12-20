"""Benchmark questions, loaded at the pinned dataset revisions (needs the `data` group).

* IBM: the dataset's own splits. `train` (45) is for tuning, `test` (30) only for final numbers.
* Wix: WixQA has no split; the 50 expert questions fixed in evaluation/manifests/wix_questions.json
  (20 `dev` for tuning, 30 `test`). Each entry stores the question's SHA-256, checked here, so the
  manifest can't silently drift from the dataset.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

from datasets import load_dataset

from scripts.import_datasets import GOLD_ID, IBM, WIX, WIX_QUESTIONS

Dataset = Literal["ibm", "wix"]
TUNING_SPLITS = {"ibm": "train", "wix": "dev"}
TEST_SPLITS = {"ibm": "test", "wix": "test"}
WORKSPACES = {"ibm": IBM.org_slug, "wix": WIX.org_slug}


@dataclass(frozen=True)
class Question:
    id: str
    dataset: Dataset
    split: str
    text: str
    gold_ids: tuple[str, ...]  # source IDs of the documents that answer it
    reference_answer: str


def load_questions(dataset: Dataset, split: str) -> list[Question]:
    if dataset == "ibm":
        rows = load_dataset(IBM.repo, "question_answers", split=split, revision=IBM.revision)
        return [
            Question(
                id=str(r["question_id"]),
                dataset="ibm",
                split=split,
                text=r["question"],
                gold_ids=tuple(GOLD_ID.findall(r["correct_answer_document_ids"])),
                reference_answer=r["correct_answer"],
            )
            for r in rows
        ]
    manifest = json.loads(WIX_QUESTIONS.read_text())
    if manifest["revision"] != WIX.revision:
        raise SystemExit("wix_questions.json was made for another dataset revision")
    expert = load_dataset(WIX.repo, manifest["config"], split="train", revision=WIX.revision)
    questions = []
    for entry in manifest[split]:
        row = expert[entry["row"]]
        if hashlib.sha256(row["question"].encode()).hexdigest() != entry["question_sha256"]:
            raise SystemExit(f"{entry['id']}: question text differs from the manifest")
        questions.append(
            Question(
                id=entry["id"],
                dataset="wix",
                split=split,
                text=row["question"],
                gold_ids=tuple(entry["gold_ids"]),
                reference_answer=row["answer"],
            )
        )
    return questions
