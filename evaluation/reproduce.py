"""Reproduce the M6 benchmark from a clean database with ONE command (acceptance criterion 4).

    uv run --group data python -m evaluation.reproduce            # ~25 min on a laptop CPU

Steps, all against a SEPARATE database and storage folder (your dev data is never touched):
  1. drop + create the `atlas_bench` database, delete data/bench_storage
  2. alembic upgrade head
  3. seed the demo workspaces          (scripts.seed_demo)
  4. import IBM all + Wix bench subset  (scripts.import_datasets; pinned dataset revisions)
  5. index everything                   (backend.workers.ingest --until-empty)
  6. benchmark the test splits          (evaluation.benchmark; tuning splits too with --tuning)

Steps 3-6 run as subprocesses with only POSTGRES_DB and LOCAL_STORAGE_ROOT overridden, so they
use exactly the code paths of normal operation. No LLM is called.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from backend.config import get_settings

BENCH_DB = "atlas_bench"
BENCH_STORAGE = Path("data/bench_storage")


def step(title: str) -> float:
    print(f"\n=== {title}", flush=True)
    return time.perf_counter()


def done(started: float) -> None:
    print(f"    done in {time.perf_counter() - started:.1f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild atlas_bench and run the benchmark")
    parser.add_argument("--tuning", action="store_true", help="also benchmark IBM train / Wix dev")
    args = parser.parse_args()

    settings = get_settings()
    if settings.postgres_db == BENCH_DB or Path(settings.local_storage_root) == BENCH_STORAGE:
        raise SystemExit("refusing: the dev database/storage must differ from the benchmark's")
    env = {
        **os.environ,
        "POSTGRES_DB": BENCH_DB,
        "LOCAL_STORAGE_ROOT": str(BENCH_STORAGE),
        "STORAGE_BACKEND": "local",
    }
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    total = time.perf_counter()

    t = step(f"1. recreate database {BENCH_DB} and {BENCH_STORAGE}/")
    admin = create_engine(settings.database_url("postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{BENCH_DB}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{BENCH_DB}"'))
    admin.dispose()
    shutil.rmtree(BENCH_STORAGE, ignore_errors=True)
    done(t)

    t = step("2. migrate")
    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = settings.database_url(BENCH_DB)
    command.upgrade(cfg, "head")
    done(t)

    python = [sys.executable, "-m"]
    stages = [
        ("3. seed workspaces", ["scripts.seed_demo"]),
        (
            "4a. import IBM (all 1,144 documents)",
            ["scripts.import_datasets", "ibm", "--sample", "all"],
        ),
        (
            "4b. import Wix (bench subset, 500 articles)",
            ["scripts.import_datasets", "wix", "--sample", "bench"],
        ),
        ("5. index (worker until the queue is empty)", ["backend.workers.ingest", "--until-empty"]),
        (
            "6. benchmark test splits",
            [
                "evaluation.benchmark",
                "--split",
                "test",
                "--out",
                f"evaluation/results/benchmark-test-{run_id}",
            ],
        ),
    ]
    if args.tuning:
        stages.append(
            (
                "6b. benchmark tuning splits",
                [
                    "evaluation.benchmark",
                    "--split",
                    "tuning",
                    "--out",
                    f"evaluation/results/benchmark-tuning-{run_id}",
                ],
            )
        )
    for title, module_args in stages:
        t = step(title)
        subprocess.run([*python, *module_args], env=env, check=True)  # noqa: S603 (fixed args)
        done(t)
    print(f"\nreproduced in {(time.perf_counter() - total) / 60:.1f} min")


if __name__ == "__main__":
    main()
