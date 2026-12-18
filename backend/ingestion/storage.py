"""Object storage for original files: local disk in development, private S3 in production (ADR-008).

Keys are tenant-prefixed: "<organization_id>/<document_id>/<sha256-prefix><ext>". The key embeds
the content hash, so a re-upload writes a new object instead of overwriting a file the worker may
be reading.
"""

import os
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from backend.config import Settings

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


class StorageError(Exception):
    pass


class ObjectStorage(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...


def object_key(organization_id: uuid.UUID, document_id: uuid.UUID, sha256: str, ext: str) -> str:
    return f"{organization_id}/{document_id}/{sha256[:16]}{ext}"


class LocalStorage:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        path = (self._root / key).resolve()
        if not path.is_relative_to(self._root) or path == self._root:
            raise StorageError("invalid storage key")  # e.g. "../../etc/passwd"
        return path

    def put(self, key: str, data: bytes, content_type: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file and rename: readers never see a half-written file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".upload-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError as exc:
            raise StorageError(f"object not found: {key}") from exc

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3Storage:
    def __init__(self, bucket: str, client: "S3Client") -> None:
        self._bucket = bucket
        self._client = client

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )

    def get(self, key: str) -> bytes:
        try:
            return self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read()
        except self._client.exceptions.NoSuchKey as exc:
            raise StorageError(f"object not found: {key}") from exc

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=key)


def make_storage(settings: Settings) -> ObjectStorage:
    if settings.storage_backend == "s3":
        if not settings.s3_bucket:
            raise StorageError("STORAGE_BACKEND=s3 requires S3_BUCKET")
        import boto3

        # Credentials come from the EC2 instance role (M8), never from keys in .env.
        client = boto3.client("s3", region_name=settings.s3_region)
        return S3Storage(settings.s3_bucket, client)
    return LocalStorage(settings.local_storage_root)
