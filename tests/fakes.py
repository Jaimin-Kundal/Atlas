"""Test doubles: deterministic embeddings and in-memory storage (no model, no disk, no cloud)."""

import hashlib
import math
import re
import time
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from backend.ingestion.storage import StorageError

DIM = 384


class FakeEmbeddings(Embeddings):
    """Hashed bag-of-words vectors: deterministic, normalized, and similar for similar texts."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim  # noqa: S324
            vec[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FailingEmbeddings(FakeEmbeddings):
    """Always fails, like a model that crashes or runs out of memory (a transient error)."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        raise RuntimeError("embedding backend unavailable")


class SlowEmbeddings(FakeEmbeddings):
    """Blocks for a long time; used to kill a worker in the middle of a job."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds = seconds

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        time.sleep(self.seconds)
        return super().embed_documents(texts)


class MemoryStorage:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = (data, content_type)

    def get(self, key: str) -> bytes:
        try:
            return self.objects[key][0]
        except KeyError as exc:
            raise StorageError(f"object not found: {key}") from exc

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)
