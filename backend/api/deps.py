"""Shared FastAPI dependencies for infrastructure objects (overridable in tests)."""

from functools import lru_cache

from backend.config import get_settings
from backend.ingestion.storage import ObjectStorage, make_storage


@lru_cache
def get_storage() -> ObjectStorage:
    return make_storage(get_settings())
