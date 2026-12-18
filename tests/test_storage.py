"""Object storage: local disk (dev) and S3 (prod, mocked with moto; no AWS calls)."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from backend.config import Settings
from backend.ingestion.storage import (
    LocalStorage,
    S3Storage,
    StorageError,
    make_storage,
    object_key,
)


def test_object_key_is_tenant_prefixed() -> None:
    org, doc = uuid.uuid4(), uuid.uuid4()
    key = object_key(org, doc, "ab" * 32, ".pdf")
    assert key == f"{org}/{doc}/{'ab' * 8}.pdf"


def test_local_roundtrip(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    store.put("org/doc/file.txt", b"hello", "text/plain")
    assert store.get("org/doc/file.txt") == b"hello"
    store.delete("org/doc/file.txt")
    with pytest.raises(StorageError, match="not found"):
        store.get("org/doc/file.txt")
    store.delete("org/doc/file.txt")  # deleting twice is fine


@pytest.mark.parametrize("key", ["../outside.txt", "/etc/passwd", "a/../../b", ""])
def test_local_rejects_keys_outside_root(tmp_path: Path, key: str) -> None:
    with pytest.raises(StorageError, match="invalid storage key"):
        LocalStorage(tmp_path / "root").put(key, b"x", "text/plain")


def test_local_leaves_no_temp_files(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    store.put("org/doc/f.txt", b"data", "text/plain")
    assert [p.name for p in (tmp_path / "org/doc").iterdir()] == ["f.txt"]


@pytest.fixture
def s3() -> Iterator[S3Storage]:
    with mock_aws():
        client = boto3.client("s3", region_name="ap-south-1")
        client.create_bucket(
            Bucket="atlas-test",
            CreateBucketConfiguration={"LocationConstraint": "ap-south-1"},
        )
        yield S3Storage("atlas-test", client)


def test_s3_roundtrip_with_encryption(s3: S3Storage) -> None:
    s3.put("org/doc/a.md", b"# Title", "text/markdown")
    assert s3.get("org/doc/a.md") == b"# Title"
    head = s3._client.head_object(Bucket="atlas-test", Key="org/doc/a.md")
    assert head["ServerSideEncryption"] == "AES256"
    assert head["ContentType"] == "text/markdown"
    s3.delete("org/doc/a.md")
    with pytest.raises(StorageError, match="not found"):
        s3.get("org/doc/a.md")


def test_s3_backend_requires_a_bucket(settings: Settings) -> None:
    with pytest.raises(StorageError, match="S3_BUCKET"):
        make_storage(settings.model_copy(update={"storage_backend": "s3", "s3_bucket": None}))
