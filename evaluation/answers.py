"""Answer quality (M6b): our cited answers vs the same Gemini model alone, graded blind by a human.

    POSTGRES_DB=atlas_bench uv run --group data python -m evaluation.answers --run   # REAL calls
    uv run --group data python -m evaluation.answers --report <run directory>  # after grading

* Questions: a fixed, seeded subset of the TEST splits (10 IBM + 10 Wix by default).
* Condition "rag": the full query graph (hybrid, top 5, evidence check, validated citations).
  An abstention before generation costs nothing.
* Condition "llm_only": the same chat model and settings, the question only, no sources.
* Calls are spaced >= --spacing seconds apart (free-tier rate limits). Real calls happen ONLY
  with --run, which needs the user's explicit approval each time (CLAUDE.md).

Outputs (evaluation/results/answers-<run>/): answers.jsonl (everything), grading_sheet.csv (one
row per answer, shuffled, condition hidden), grading.html (the same rows as an offline grading
page that exports the graded CSV), grading_key.csv (item -> condition; don't open it while
grading), summary.json (calls, tokens, estimated cost, latency, abstentions).

    uv run --group data python -m evaluation.answers --page <run directory>   # rebuild the page
"""

import argparse
import csv
import json
import random
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy import select

from backend.auth.deps import TenantContext
from backend.config import get_settings
from backend.database.models import Organization, Role
from backend.database.session import get_sessionmaker
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files
from backend.rag.citations import validate_answer
from backend.rag.graph import QueryGraph, build_query_graph, run_query
from backend.rag.llm import make_chat_model
from backend.rag.nodes import GraphDeps
from backend.retrieval.service import Method
from evaluation.metrics import percentile
from evaluation.questions import TEST_SPLITS, WORKSPACES, Question, load_questions

# Verified 18 Dec 2026 on Google's pricing page (ADR-017); paid tier, per 1M tokens.
PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M = 0.30, 2.50
PRODUCTS = {"ibm": "IBM watsonx", "wix": "Wix"}
GRADES = "correct | partial | incorrect | abstained"
REPORT_GRADES = ("correct", "partial", "incorrect", "abstained", "error")
PAGE_TEMPLATE = Path(__file__).with_name("grading_page.html")
SUPPORT = "yes | partly | no | n/a"

BASELINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about {product} from your own knowledge; no documents are "
            'provided. Be concise. If you don\'t know, set "abstained" to true. Reply with one '
            'JSON object only: {{"answer": string, "citations": [], "abstained": boolean}}.',
        ),
        ("human", "Question: {question}"),
    ]
)


@dataclass(frozen=True)
class AnswerRecord:
    question_id: str
    dataset: str
    condition: str  # "rag" | "llm_only"
    question: str
    reference_answer: str
    answer: str
    abstain_reason: str | None
    cited: list[dict[str, str]]  # label, source_id, title, text of each cited chunk
    model_called: bool
    input_tokens: int
    output_tokens: int
    total_ms: float
    error: str | None


def pick_questions(per_dataset: int, seed: int) -> list[Question]:
    chosen: list[Question] = []
    for dataset in ("ibm", "wix"):
        pool = load_questions(dataset, TEST_SPLITS[dataset])
        sample = random.Random(seed).sample(pool, per_dataset)  # noqa: S311 (reproducible)
        chosen += sorted(sample, key=lambda q: q.id)
    return chosen


def answer_with_documents(graph: QueryGraph, tenant: TenantContext, q: Question) -> AnswerRecord:
    started = time.perf_counter()
    error = None
    try:
        state = run_query(graph, tenant, q.text, method=Method.HYBRID, top_k=5)
    except Exception as exc:  # a failed call is recorded, not fatal for the whole run
        return _failed(q, "rag", exc, started)
    by_id = {c.hit.chunk_id: c for c in state["context"]}
    cited = [
        {
            "label": f"S{by_id[cid].rank}",
            "source_id": by_id[cid].hit.source_id,
            "title": by_id[cid].hit.title,
            "text": by_id[cid].hit.text,
        }
        for cid in state["cited_chunk_ids"]
    ]
    usage = state.get("usage") or {}
    if state.get("generation_error"):
        error = state["generation_error"]
    return AnswerRecord(
        question_id=q.id,
        dataset=q.dataset,
        condition="rag",
        question=q.text,
        reference_answer=q.reference_answer,
        answer=state["answer"],
        abstain_reason=state["abstain_reason"],
        cited=cited,
        model_called="raw_output" in state,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        total_ms=state["timings"]["total_ms"],
        error=error,
    )


def answer_alone(chat: BaseChatModel, q: Question) -> AnswerRecord:
    started = time.perf_counter()
    messages = BASELINE_PROMPT.format_messages(product=PRODUCTS[q.dataset], question=q.text)
    try:
        reply = chat.invoke(messages)
    except Exception as exc:
        return _failed(q, "llm_only", exc, started)
    result = validate_answer(reply.text, {})  # no sources: any citation would be invalid
    answer = result.answer
    reason = result.abstain_reason
    if reason == "missing_citation":  # expected here: the baseline has nothing to cite
        try:
            answer = json.loads(reply.text)["answer"].strip()
            reason = None if answer else "model_abstained"
        except (ValueError, KeyError, TypeError, AttributeError):
            reason = "unparseable_output"
    usage = getattr(reply, "usage_metadata", None) or {}
    return AnswerRecord(
        question_id=q.id,
        dataset=q.dataset,
        condition="llm_only",
        question=q.text,
        reference_answer=q.reference_answer,
        answer=answer,
        abstain_reason=reason,
        cited=[],
        model_called=True,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        total_ms=(time.perf_counter() - started) * 1000,
        error=None,
    )


def _failed(q: Question, condition: str, exc: Exception, started: float) -> AnswerRecord:
    return AnswerRecord(
        q.id,
        q.dataset,
        condition,
        q.text,
        q.reference_answer,
        "",
        "error",
        [],
        True,
        0,
        0,
        (time.perf_counter() - started) * 1000,
        type(exc).__name__,
    )


def write_outputs(
    out: Path, records: Sequence[AnswerRecord], seed: int, run_info: dict[str, object]
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "answers.jsonl").open("w") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r)) + "\n")

    items = list(records)
    random.Random(seed).shuffle(items)  # noqa: S311 (blind order, reproducible)
    with (
        (out / "grading_sheet.csv").open("w", newline="") as sheet,
        (out / "grading_key.csv").open("w", newline="") as key,
    ):
        s, k = csv.writer(sheet), csv.writer(key)
        s.writerow(
            [
                "item",
                "dataset",
                "question",
                "reference_answer",
                "answer",
                "cited_passages",
                f"grade ({GRADES})",
                f"citations_support ({SUPPORT})",
                "notes",
            ]
        )
        k.writerow(["item", "question_id", "condition"])
        for n, r in enumerate(items, start=1):
            item = f"A{n:02d}"
            passages = "\n\n".join(f"[{c['label']}] {c['title']}: {c['text']}" for c in r.cited)
            shown = r.answer or f"(no answer: {r.abstain_reason})"
            s.writerow(
                [item, r.dataset, r.question, r.reference_answer, shown, passages, "", "", ""]
            )
            k.writerow([item, r.question_id, r.condition])

    called = [r for r in records if r.model_called and r.error is None]
    tokens_in = sum(r.input_tokens for r in records)
    tokens_out = sum(r.output_tokens for r in records)
    rag_ms = [r.total_ms for r in records if r.condition == "rag" and r.error is None]
    summary = {
        **run_info,
        "answers": len(records),
        "model_calls_ok": len(called),
        "errors": Counter(r.error for r in records if r.error),
        "abstentions": Counter(
            f"{r.condition}:{r.abstain_reason}" for r in records if r.abstain_reason
        ),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "estimated_cost_usd_paid_tier": round(
            tokens_in / 1e6 * PRICE_INPUT_PER_M + tokens_out / 1e6 * PRICE_OUTPUT_PER_M, 5
        ),
        "rag_end_to_end_ms": {
            "p50": round(percentile(rag_ms, 50), 1) if rag_ms else None,
            "p95": round(percentile(rag_ms, 95), 1) if rag_ms else None,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_grading_page(out)


def write_grading_page(out: Path) -> Path:
    """grading.html: the sheet's rows as cards, offline, condition still hidden.

    Passages come from answers.jsonl, joined through the key by item; the page itself never
    contains the condition. Rows without an answer are pre-filled: a provider error is locked as
    "error" (nothing to grade), a declined answer starts as "abstained" (changeable).
    """
    with (out / "grading_key.csv").open() as fh:
        key = {row["item"]: (row["question_id"], row["condition"]) for row in csv.DictReader(fh)}
    with (out / "answers.jsonl").open() as fh:
        by_answer = {(r["question_id"], r["condition"]): r for r in map(json.loads, fh)}
    with (out / "grading_sheet.csv").open() as fh:
        reader = csv.reader(fh)
        columns = next(reader)
        rows = list(reader)

    items = []
    for raw in rows:
        record = by_answer[key[raw[0]]]
        no_answer = None if record["answer"] else ("error" if record["error"] else "declined")
        items.append(
            {
                "item": raw[0],
                "dataset": raw[1],
                "question": raw[2],
                "reference": raw[3],
                "answer": record["answer"],
                "passages": record["cited"],
                "no_answer": no_answer,
                "grade": raw[6]
                or {"error": "error", "declined": "abstained"}.get(no_answer or "", ""),
                "support": raw[7],
                "notes": raw[8],
                "locked": no_answer == "error",
                "raw": raw,
            }
        )
    data = {"run": out.name, "columns": columns, "items": items}
    # Escaping every "<" keeps dataset text from ever closing the <script> element.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = out / "grading.html"
    page.write_text(PAGE_TEMPLATE.read_text().replace("__DATA__", payload))
    return page


def grade_report(out: Path, sheet: Path | None = None) -> str:
    """Join the filled-in sheet (default: the run's grading_sheet.csv, or the CSV downloaded from
    grading.html) with the key and count grades per condition and dataset."""
    with (out / "grading_key.csv").open() as fh:
        condition = {row["item"]: row["condition"] for row in csv.DictReader(fh)}
    counts: Counter[tuple[str, str, str]] = Counter()
    support: Counter[tuple[str, str]] = Counter()
    with (sheet or out / "grading_sheet.csv").open() as fh:
        for row in csv.DictReader(fh):
            grade_col = next(c for c in row if c.startswith("grade"))
            support_col = next(c for c in row if c.startswith("citations_support"))
            grade = row[grade_col].strip().lower()
            if not grade:
                raise SystemExit(f"{row['item']} is not graded yet")
            if grade not in REPORT_GRADES:
                raise SystemExit(f"{row['item']}: unknown grade {grade!r}")
            counts[(condition[row["item"]], row["dataset"], grade)] += 1
            if condition[row["item"]] == "rag":
                support[(row["dataset"], row[support_col].strip().lower() or "n/a")] += 1
    lines = [
        "| Condition | Dataset | " + " | ".join(REPORT_GRADES) + " |",
        "|---|---|" + "---|" * len(REPORT_GRADES),
    ]
    for cond in ("rag", "llm_only"):
        for ds in ("ibm", "wix"):
            cells = [str(counts[(cond, ds, g)]) for g in REPORT_GRADES]
            lines.append(f"| {cond} | {ds} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Citation support (rag answers): "
        + ", ".join(f"{d} {s}: {n}" for (d, s), n in sorted(support.items())),
    ]
    return "\n".join(lines)


def run(
    questions: Sequence[Question],
    graph: QueryGraph,
    chat: BaseChatModel,
    tenants: dict[str, TenantContext],
    spacing: float,
    sleep: Callable[[float], None] = time.sleep,
) -> list[AnswerRecord]:
    records: list[AnswerRecord] = []
    last_call = 0.0
    for q in questions:
        for condition in ("rag", "llm_only"):
            wait = spacing - (time.monotonic() - last_call)
            if last_call and wait > 0:
                sleep(wait)
            if condition == "rag":
                record = answer_with_documents(graph, tenants[q.dataset], q)
            else:
                record = answer_alone(chat, q)
            if record.model_called:
                last_call = time.monotonic()
            records.append(record)
            print(
                f"{q.id} {condition}: {record.abstain_reason or 'answered'} "
                f"({record.input_tokens} in / {record.output_tokens} out)",
                flush=True,
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer quality vs LLM-only (REAL Gemini calls)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="make the real calls (needs approval)")
    mode.add_argument("--report", type=Path, help="summarize a graded run directory")
    mode.add_argument("--page", type=Path, help="(re)build grading.html for a run directory")
    parser.add_argument("--sheet", type=Path, help="graded CSV for --report (default: the run's)")
    parser.add_argument("--per-dataset", type=int, default=10)
    parser.add_argument("--spacing", type=float, default=5.0, help="seconds between model calls")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    if args.report:
        print(grade_report(args.report, args.sheet))
        return
    if args.page:
        print(f"open {write_grading_page(args.page)} in a browser")
        return

    settings = get_settings()
    chat = make_chat_model(settings)
    model_dir = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    sessions = get_sessionmaker()
    graph = build_query_graph(
        GraphDeps(
            sessions,
            BgeEmbeddings(model_dir),
            chat,
            settings.retrieval_candidates,
            settings.rrf_k,
            settings.evidence_min_similarity,
        )
    )
    with sessions() as db:
        tenants = {
            ds: TenantContext(
                uuid.uuid4(),
                db.scalars(select(Organization.id).where(Organization.slug == slug)).one(),
                Role.MEMBER,
            )
            for ds, slug in WORKSPACES.items()
        }
    questions = pick_questions(args.per_dataset, args.seed)
    started = datetime.now(UTC)
    records = run(questions, graph, chat, tenants, args.spacing)
    out = Path(f"evaluation/results/answers-{started.strftime('%Y%m%dT%H%M%SZ')}")
    write_outputs(
        out,
        records,
        args.seed,
        {
            "run_at": started.isoformat(timespec="seconds"),
            "database": settings.postgres_db,
            "model": settings.gemini_model,
            "thinking_level": settings.gemini_thinking_level,
            "questions": [q.id for q in questions],
            "seed": args.seed,
            "spacing_seconds": args.spacing,
            "prices_per_million_usd": {"input": PRICE_INPUT_PER_M, "output": PRICE_OUTPUT_PER_M},
        },
    )
    print((out / "summary.json").read_text())
    print(f"grade {out / 'grading_sheet.csv'}, then: python -m evaluation.answers --report {out}")


if __name__ == "__main__":
    main()
