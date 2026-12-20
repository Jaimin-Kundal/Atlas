"""M6b answer-quality script with the FAKE chat model: run loop, blind sheet, grade report."""

import csv
import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.auth.deps import TenantContext
from backend.database.models import Role
from backend.rag.graph import build_query_graph
from backend.rag.nodes import GraphDeps
from evaluation.answers import answer_alone, grade_report, run, write_outputs
from evaluation.questions import Question
from tests.fakes import FakeEmbeddings, ScriptedChatModel, answer_json
from tests.helpers.tenants import World, build_world

Sessions = sessionmaker[Session]


@pytest.fixture
def world(committed_sessions: Sessions) -> World:
    return build_world(committed_sessions)


def questions(world: World) -> list[Question]:
    return [
        Question("ibm-1", "ibm", "test", world.a.canary, ("a-roadmap",), "ref A"),
        Question("wix-1", "wix", "test", "zebra xylophone quantum", ("b-roadmap",), "ref B"),
    ]


def test_run_answers_both_conditions_and_spaces_real_calls(
    world: World, committed_sessions: Sessions
) -> None:
    chat = world.chat
    chat.replies.extend(
        [
            answer_json("From the roadmap [S1].", ["S1"]),  # ibm rag
            answer_json("I believe it's about plans.", []),  # ibm llm_only
            answer_json("", [], abstained=True),  # wix llm_only (wix rag abstains, no call)
        ]
    )
    graph = build_query_graph(
        GraphDeps(committed_sessions, FakeEmbeddings(), chat, min_similarity=0.3)
    )
    tenants = {
        "ibm": TenantContext(world.a.member.id, world.a.org_id, Role.MEMBER),
        "wix": TenantContext(world.b.member.id, world.b.org_id, Role.MEMBER),
    }
    waits: list[float] = []
    records = run(questions(world), graph, chat, tenants, spacing=5.0, sleep=waits.append)

    assert [(r.question_id, r.condition) for r in records] == [
        ("ibm-1", "rag"),
        ("ibm-1", "llm_only"),
        ("wix-1", "rag"),
        ("wix-1", "llm_only"),
    ]
    rag = records[0]
    assert rag.answer == "From the roadmap [S1]." and rag.abstain_reason is None
    assert rag.cited[0]["source_id"] == "a-roadmap" and world.a.canary in rag.cited[0]["text"]
    assert rag.input_tokens == 100
    assert records[1].answer == "I believe it's about plans." and records[1].abstain_reason is None
    assert records[2].abstain_reason in {"no_results", "low_similarity"}
    assert records[2].model_called is False
    assert records[3].abstain_reason == "model_abstained"
    assert len(chat.calls) == 3  # the evidence check saved one call
    # It waits before every attempt that MIGHT call the model (it can't know in advance that the
    # wix rag attempt will abstain), never before the first: 3 waits, none longer than 5 s.
    assert len(waits) == 3 and all(0 < w <= 5.0 for w in waits)
    baseline = chat.calls[1]  # system rules + the question; no <source> blocks at all
    assert [m.type for m in baseline] == ["system", "human"]
    assert "<source" not in str(baseline[1].content)
    assert world.b.canary not in str(chat.calls)  # tenant B's text never reaches the model


def test_baseline_failure_is_recorded_not_fatal() -> None:
    chat = ScriptedChatModel(replies=[TimeoutError("slow")])
    q = Question("q", "ibm", "test", "What is a space?", ("x",), "ref")
    record = answer_alone(chat, q)
    assert (record.error, record.abstain_reason, record.answer) == ("TimeoutError", "error", "")


def test_sheet_is_blind_and_report_joins_the_key(
    tmp_path: Path, world: World, committed_sessions: Sessions
) -> None:
    chat = world.chat
    chat.replies.extend([answer_json("Roadmap [S1].", ["S1"]), answer_json("Guess.", [])] * 2)
    graph = build_query_graph(
        GraphDeps(committed_sessions, FakeEmbeddings(), chat, min_similarity=0.0)
    )
    tenants = {
        "ibm": TenantContext(world.a.member.id, world.a.org_id, Role.MEMBER),
        "wix": TenantContext(world.b.member.id, world.b.org_id, Role.MEMBER),
    }
    qs = [
        questions(world)[0],
        Question("wix-1", "wix", "test", world.b.canary, ("b-roadmap",), "ref B"),
    ]
    records = run(qs, graph, chat, tenants, spacing=0.0, sleep=lambda s: None)
    write_outputs(tmp_path, records, seed=13, run_info={"model": "fake"})

    sheet_text = (tmp_path / "grading_sheet.csv").read_text()
    assert "rag" not in sheet_text.split("\n")[0] and "llm_only" not in sheet_text  # blind
    with (tmp_path / "grading_sheet.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["item"] for r in rows) == ["A01", "A02", "A03", "A04"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["input_tokens"] == 400 and summary["output_tokens"] == 80
    assert summary["estimated_cost_usd_paid_tier"] == pytest.approx(
        400 / 1e6 * 0.30 + 80 / 1e6 * 2.5
    )

    with pytest.raises(SystemExit, match="not graded"):
        grade_report(tmp_path)

    # Grade: every rag answer correct, every llm_only answer incorrect.
    with (tmp_path / "grading_key.csv").open() as fh:
        condition = {r["item"]: r["condition"] for r in csv.DictReader(fh)}
    grade_col = next(c for c in rows[0] if c.startswith("grade"))
    support_col = next(c for c in rows[0] if c.startswith("citations_support"))
    for r in rows:
        rag = condition[r["item"]] == "rag"
        r[grade_col] = "correct" if rag else "incorrect"
        r[support_col] = "yes" if rag else ""
    with (tmp_path / "grading_sheet.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = grade_report(tmp_path)
    assert "| Condition | Dataset | correct | partial | incorrect | abstained | error |" in report
    assert "| rag | ibm | 1 | 0 | 0 | 0 | 0 |" in report
    assert "| llm_only | wix | 0 | 0 | 1 | 0 | 0 |" in report
    assert "ibm yes: 1" in report and "wix yes: 1" in report


def test_grading_page_is_blind_safe_and_prefills_unanswerable_rows(
    tmp_path: Path, world: World, committed_sessions: Sessions
) -> None:
    chat = ScriptedChatModel(
        replies=[
            answer_json("Roadmap [S1] </script><script>alert(1)</script>", ["S1"]),
            TimeoutError("provider down"),  # llm_only fails -> locked "error"
        ]
    )
    graph = build_query_graph(
        GraphDeps(committed_sessions, FakeEmbeddings(), chat, min_similarity=0.0)
    )
    tenants = {"ibm": TenantContext(world.a.member.id, world.a.org_id, Role.MEMBER)}
    records = run(questions(world)[:1], graph, chat, tenants, spacing=0.0, sleep=lambda s: None)
    write_outputs(tmp_path, records, seed=13, run_info={})

    html = (tmp_path / "grading.html").read_text()
    data_block = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert "<" not in data_block  # document/answer text can't close the script element
    data = json.loads(data_block)
    assert "llm_only" not in json.dumps(data) and '"condition"' not in json.dumps(data)
    by_answer = {i["no_answer"]: i for i in data["items"]}
    assert by_answer["error"]["grade"] == "error" and by_answer["error"]["locked"] is True
    assert by_answer[None]["passages"][0]["source_id"] == "a-roadmap"
    assert "</script><script>" in by_answer[None]["answer"]  # kept as text, shown via textContent
