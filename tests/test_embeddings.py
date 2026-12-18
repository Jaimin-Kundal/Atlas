"""The real bge-small model (official weights, pinned revision). Runs offline once cached."""

from pathlib import Path

import numpy as np
import pytest

from backend.config import Settings
from backend.ingestion.embeddings import BgeEmbeddings
from backend.ingestion.model_files import ensure_model_files


@pytest.fixture(scope="module")
def embedder(settings: Settings) -> BgeEmbeddings:
    path: Path = ensure_model_files(settings.model_dir, settings.embedding_model_revision)
    return BgeEmbeddings(path)


def test_model_loads_lazily(settings: Settings) -> None:
    lazy = BgeEmbeddings(ensure_model_files(settings.model_dir))
    assert lazy._model is None  # nothing loaded until the first embedding call


def test_vectors_have_384_dims_and_unit_length(embedder: BgeEmbeddings) -> None:
    vectors = np.array(embedder.embed_documents(["first passage", "second passage"]))
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_query_uses_the_instruction_prefix(embedder: BgeEmbeddings) -> None:
    text = "custom domain setup"
    as_query = np.array(embedder.embed_query(text))
    as_passage = np.array(embedder.embed_documents([text])[0])
    assert not np.allclose(as_query, as_passage)  # different input -> different vector


def test_related_passage_scores_higher_than_unrelated(embedder: BgeEmbeddings) -> None:
    query = np.array(embedder.embed_query("how do I connect my own domain name to my site"))
    related, unrelated = np.array(
        embedder.embed_documents(
            [
                "To connect a domain you purchased elsewhere, update its DNS records.",
                "Foundation models can be tuned with prompt tuning in watsonx.ai.",
            ]
        )
    )
    assert query @ related > query @ unrelated


def test_empty_input_does_not_load_the_model(settings: Settings) -> None:
    lazy = BgeEmbeddings(ensure_model_files(settings.model_dir))
    assert lazy.embed_documents([]) == []
    assert lazy._model is None
