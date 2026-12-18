"""Subprocess used by test_worker: claims one job, then hangs inside embedding until killed.

    python -m tests.helpers.crashing_worker <storage_root> <started_marker_path>

Database settings come from the environment (the test points POSTGRES_DB at the test database).
"""

import sys
from pathlib import Path

from backend.config import get_settings
from backend.database.session import get_sessionmaker
from backend.ingestion.model_files import ensure_model_files
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.storage import LocalStorage
from backend.ingestion.tokens import BgeTokenCounter
from backend.workers.ingest import Worker
from tests.fakes import SlowEmbeddings


class MarkingSlowEmbeddings(SlowEmbeddings):
    def __init__(self, marker: Path) -> None:
        super().__init__(seconds=120)
        self.marker = marker

    def embed_documents(self, texts):  # type: ignore[no-untyped-def]
        self.marker.write_text("embedding started")  # tells the test: kill me now
        return super().embed_documents(texts)


def main() -> None:
    storage_root, marker = Path(sys.argv[1]), Path(sys.argv[2])
    settings = get_settings()
    splitter = TokenAwareSplitter(
        BgeTokenCounter(ensure_model_files(settings.model_dir, include_weights=False))
    )
    worker = Worker(
        get_sessionmaker(),
        LocalStorage(storage_root),
        MarkingSlowEmbeddings(marker),
        splitter,
        settings,
    )
    worker.run_once()


if __name__ == "__main__":
    main()
