"""GET /workspace and GET /benchmark (M7): own-workspace facts only; numbers read, not invented."""

import json
from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.config import Settings, get_settings
from backend.database.models import Document, Role
from tests.conftest import MakeChunk, MakeOrg, MakeUser

Header = Callable[..., dict[str, str]]
MakeDoc = Callable[..., Document]


def _imported(doc: Document, dataset: str, revision: str, imported_at: str) -> None:
    doc.source_metadata = {
        "origin": "dataset",
        "dataset": dataset,
        "revision": revision,
        "license": "mit",
        "imported_at": imported_at,
    }


def test_workspace_counts_only_the_callers_documents(
    client: TestClient,
    db: Session,
    make_org: MakeOrg,
    make_user: MakeUser,
    make_document: MakeDoc,
    make_chunk: MakeChunk,
    auth_header: Header,
) -> None:
    mine, other = make_org("mine"), make_org("other")
    a = make_document(mine)
    a.status = "indexed"
    _imported(a, "org/data", "rev1", "2026-12-17T10:00:00+00:00")
    b = make_document(mine)
    b.status = "indexed"
    _imported(b, "org/data", "rev1", "2026-12-18T09:00:00+00:00")
    make_document(mine)  # an upload: pending, no dataset provenance
    make_chunk(a, "alpha text")
    make_chunk(b, "beta text")
    for _ in range(3):  # the other tenant's documents and chunks must not be counted
        d = make_document(other)
        d.status = "indexed"
        _imported(d, "org/data", "rev1", "2026-01-01T00:00:00+00:00")
        make_chunk(d, "other text")
    db.flush()

    body = client.get("/workspace", headers=auth_header(make_user(mine))).json()

    assert body["slug"] == "mine"
    assert body["role"] == "member"
    assert body["documents"] == {"indexed": 2, "pending": 1}
    assert body["total_documents"] == 3
    assert body["chunks"] == 2
    assert body["corpora"] == [
        {
            "dataset": "org/data",
            "revision": "rev1",
            "license": "mit",
            "documents": 2,
            "first_imported_at": "2026-12-17T10:00:00+00:00",
            "last_imported_at": "2026-12-18T09:00:00+00:00",
        }
    ]


def test_workspace_reports_the_admin_role(
    client: TestClient, make_org: MakeOrg, make_user: MakeUser, auth_header: Header
) -> None:
    org = make_org("solo")
    body = client.get("/workspace", headers=auth_header(make_user(org, Role.ADMIN))).json()
    assert (body["role"], body["total_documents"], body["corpora"]) == ("admin", 0, [])
    assert body["upload_max_bytes"] == get_settings().max_upload_bytes
    assert ".pdf" in body["upload_extensions"]


def test_workspace_and_benchmark_need_a_token(client: TestClient) -> None:
    assert client.get("/workspace").status_code == 401
    assert client.get("/benchmark").status_code == 401


# ---------- benchmark ----------


def _row(dataset: str, method: str, recall5: float) -> dict[str, object]:
    metrics = {"recall@5": recall5, "recall@10": 0.9, "mrr@10": 0.8, "ndcg@10": 0.7}
    return {
        "dataset": dataset,
        "split": "test",
        "method": method,
        "n": 30,
        "means": metrics,
        "ci95": {k: [v - 0.1, v] for k, v in metrics.items()},
        "latency_p50_ms": 12.5,
        "latency_p95_ms": 20.25,
    }


def _write_run(root: Path, name: str, rows: list[dict[str, object]]) -> None:
    run = root / name
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(rows))
    (run / "config.json").write_text(
        json.dumps({"run_at": name[-16:], "git": {"commit": "abc123", "dirty": False}})
    )
    (run / "corpus.json").write_text(json.dumps({"ibm": {"documents": 7, "chunks": 11}}))


def _client_with_results(client: TestClient, settings: Settings, root: Path) -> TestClient:
    override = settings.model_copy(
        update={"benchmark_results_root": str(root), "benchmark_datasets": {"mine": "ibm"}}
    )
    client.app.dependency_overrides[get_settings] = lambda: override  # type: ignore[attr-defined]
    return client


def test_benchmark_returns_the_latest_run_for_the_callers_dataset_only(
    client: TestClient,
    settings: Settings,
    tmp_path: Path,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: Header,
) -> None:
    _write_run(tmp_path, "benchmark-test-20260101T000000Z", [_row("ibm", "hybrid", 0.1)])
    _write_run(
        tmp_path,
        "benchmark-test-20261218T080345Z",
        [_row("wix", "hybrid", 0.5), _row("ibm", "hybrid", 0.95), _row("ibm", "keyword", 0.6)],
    )
    _write_run(tmp_path, "benchmark-tuning-20991231T000000Z", [_row("ibm", "hybrid", 0.0)])
    client = _client_with_results(client, settings, tmp_path)

    body = client.get("/benchmark", headers=auth_header(make_user(make_org("mine")))).json()

    assert body["available"] is True
    assert body["run"] == "benchmark-test-20261218T080345Z"  # newest test run, never tuning
    assert (body["git_commit"], body["git_dirty"]) == ("abc123", False)
    assert (body["corpus_documents"], body["corpus_chunks"]) == (7, 11)
    assert [m["method"] for m in body["methods"]] == ["keyword", "hybrid"]  # display order
    hybrid = body["methods"][1]
    assert hybrid["means"]["recall@5"] == 0.95  # ibm's row, not wix's 0.5
    assert hybrid["ci95"]["recall@5"] == [0.85, 0.95]
    assert (hybrid["questions"], hybrid["latency_p95_ms"]) == (30, 20.25)


def test_benchmark_is_unavailable_when_nothing_was_measured(
    client: TestClient,
    settings: Settings,
    tmp_path: Path,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: Header,
) -> None:
    client = _client_with_results(client, settings, tmp_path)  # empty folder
    mine = auth_header(make_user(make_org("mine")))
    unmapped = auth_header(make_user(make_org("unmapped")))
    assert client.get("/benchmark", headers=mine).json() == {
        "available": False,
        "run": None,
        "run_at": None,
        "split": None,
        "git_commit": None,
        "git_dirty": None,
        "corpus_documents": None,
        "corpus_chunks": None,
        "methods": [],
    }

    _write_run(tmp_path, "benchmark-test-20261218T080345Z", [_row("wix", "hybrid", 0.5)])
    assert client.get("/benchmark", headers=mine).json()["available"] is False  # no ibm rows
    assert client.get("/benchmark", headers=unmapped).json()["available"] is False


def test_benchmark_treats_a_malformed_summary_as_not_measured(
    client: TestClient,
    settings: Settings,
    tmp_path: Path,
    make_org: MakeOrg,
    make_user: MakeUser,
    auth_header: Header,
) -> None:
    broken = _row("ibm", "hybrid", 0.9)
    del broken["latency_p95_ms"]
    _write_run(tmp_path, "benchmark-test-20261218T080345Z", [broken])
    client = _client_with_results(client, settings, tmp_path)
    body = client.get("/benchmark", headers=auth_header(make_user(make_org("mine")))).json()
    assert body["available"] is False
