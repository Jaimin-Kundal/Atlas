"""bge-small-en-v1.5 embeddings behind LangChain's Embeddings interface (ADR-002).

* Official BAAI ONNX weights at a pinned revision, run by fastembed (ONNX Runtime, no PyTorch).
* CLS pooling + L2 normalization, as the model card specifies; so cosine distance equals
  1 - dot product.
* Queries get the BGE retrieval instruction prefix; passages do not.
* The model loads lazily on first use and is shared by the process (ADR-011: the worker must not
  hold the model in memory until it actually has work).
"""

import threading
from collections.abc import Sequence
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from langchain_core.embeddings import Embeddings

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_CUSTOM_MODEL_NAME = "atlas/bge-small-en-v1.5-official"
_registered = False
_register_lock = threading.Lock()


def _register_model(dim: int) -> None:
    """Tell fastembed how to run the official files (fastembed's default is a quantized copy)."""
    global _registered
    with _register_lock:
        if _registered:
            return
        TextEmbedding.add_custom_model(
            model=_CUSTOM_MODEL_NAME,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf="BAAI/bge-small-en-v1.5"),
            dim=dim,
            model_file="onnx/model.onnx",
        )
        _registered = True


class BgeEmbeddings(Embeddings):
    def __init__(self, model_path: Path, *, dim: int = 384, batch_size: int = 32) -> None:
        self._model_path = model_path
        self._dim = dim
        self._batch_size = batch_size
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> TextEmbedding:
        with self._lock:
            if self._model is None:
                _register_model(self._dim)
                self._model = TextEmbedding(
                    model_name=_CUSTOM_MODEL_NAME,
                    specific_model_path=str(self._model_path),  # local files only, no download
                )
            return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._get_model().passage_embed(list(texts), batch_size=self._batch_size)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        (vector,) = self._get_model().query_embed(BGE_QUERY_INSTRUCTION + text)
        return [float(x) for x in vector]
