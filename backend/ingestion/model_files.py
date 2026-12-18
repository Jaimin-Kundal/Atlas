"""Download the official bge-small-en-v1.5 files at a pinned revision (ADR-002).

    python -m backend.ingestion.model_files            # into $MODEL_DIR (default data/models)

Pinning the revision makes embeddings reproducible: the same text always gives the same vector,
and a silent upstream model change cannot invalidate the index. If the files are already present,
nothing is downloaded, so containers can run fully offline once the image is built.

Deliberately independent of backend.config: it runs during the Docker build, where no database
settings exist.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
WEIGHT_FILES = ["onnx/model.onnx", "config.json", "vocab.txt"]


def model_path(model_dir: str | Path, revision: str = DEFAULT_REVISION) -> Path:
    return Path(model_dir) / f"bge-small-en-v1.5@{revision[:12]}"


def ensure_model_files(
    model_dir: str | Path, revision: str = DEFAULT_REVISION, *, include_weights: bool = True
) -> Path:
    """Return the local directory with the model files, downloading only what is missing."""
    target = model_path(model_dir, revision)
    wanted = TOKENIZER_FILES + (WEIGHT_FILES if include_weights else [])
    if all((target / name).exists() for name in wanted):
        return target
    snapshot_download(
        repo_id=REPO_ID, revision=revision, allow_patterns=wanted, local_dir=str(target)
    )
    return target


if __name__ == "__main__":
    path = ensure_model_files(os.environ.get("MODEL_DIR", "data/models"))
    print(f"model files ready in {path}")
