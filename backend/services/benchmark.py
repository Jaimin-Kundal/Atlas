"""Read the latest M6 retrieval benchmark (test split) for one workspace, for the playground (M7).

The numbers are never computed here: they are read from the files `evaluation.benchmark` wrote
(summary.json, config.json, corpus.json). Only the caller's own dataset is returned. Anything
missing or malformed means "not measured", never a default or placeholder value.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN_PREFIX = "benchmark-test-"  # test split only: the honest final numbers (ADR-022)
METRICS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")
METHOD_ORDER = {"keyword": 0, "semantic": 1, "hybrid": 2}  # display order


@dataclass(frozen=True)
class MethodResult:
    method: str
    questions: int
    means: dict[str, float]
    ci95: dict[str, tuple[float, float]]
    latency_p50_ms: float
    latency_p95_ms: float


@dataclass(frozen=True)
class BenchmarkRun:
    run: str  # results folder name, e.g. benchmark-test-20261218T080345Z
    run_at: str | None
    split: str
    git_commit: str | None
    git_dirty: bool | None
    corpus_documents: int | None
    corpus_chunks: int | None
    methods: list[MethodResult]


def latest_run_dir(root: Path) -> Path | None:
    """The newest benchmark-test-<UTC timestamp> folder (the timestamp sorts as text)."""
    runs = sorted(p for p in root.glob(f"{RUN_PREFIX}*") if (p / "summary.json").is_file())
    return runs[-1] if runs else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _method(row: dict[str, Any]) -> MethodResult:
    """One summary row; raises KeyError/TypeError/ValueError if anything is missing."""
    return MethodResult(
        method=str(row["method"]),
        questions=int(row["n"]),
        means={m: float(row["means"][m]) for m in METRICS},
        ci95={m: (float(row["ci95"][m][0]), float(row["ci95"][m][1])) for m in METRICS},
        latency_p50_ms=float(row["latency_p50_ms"]),
        latency_p95_ms=float(row["latency_p95_ms"]),
    )


def load_benchmark(root: Path, dataset: str) -> BenchmarkRun | None:
    """The latest test-split run's rows for `dataset`, or None if there is nothing valid."""
    run_dir = latest_run_dir(root)
    if run_dir is None:
        return None
    summary = _read_json(run_dir / "summary.json")
    if not isinstance(summary, list):
        return None
    rows = [row for row in summary if isinstance(row, dict) and row.get("dataset") == dataset]
    try:
        methods = [_method(row) for row in rows]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if not methods:
        return None
    split = {str(row.get("split")) for row in rows}

    config = _as_dict(_read_json(run_dir / "config.json"))
    git = _as_dict(config.get("git"))
    corpus = _as_dict(_as_dict(_read_json(run_dir / "corpus.json")).get(dataset))

    return BenchmarkRun(
        run=run_dir.name,
        run_at=config.get("run_at"),
        split=split.pop() if len(split) == 1 else "test",
        git_commit=git.get("commit"),
        git_dirty=git.get("dirty"),
        corpus_documents=corpus.get("documents"),
        corpus_chunks=corpus.get("chunks"),
        methods=sorted(methods, key=lambda m: METHOD_ORDER.get(m.method, len(METHOD_ORDER))),
    )
