"""Copy stored originals from a local folder into S3 (M8.3, one-time move to production).

    python -m scripts.upload_storage <folder>       (in the backend container on the server)

Keys keep the layout of backend/ingestion/storage.py, "<organization_id>/<document_id>/<file>",
so the storage keys in the restored database stay valid. Files that don't match that layout or
the upload allow-list (temp files, anything else) are skipped and counted. A re-run overwrites
with the same bytes. Credentials come from the EC2 instance role; nothing here touches the
database.
"""

import re
import sys
from pathlib import Path

from backend.config import get_settings
from backend.ingestion.registration import CONTENT_TYPES
from backend.ingestion.storage import ObjectStorage, make_storage

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
KEY_PATTERN = re.compile(rf"^{_UUID}/{_UUID}/[0-9a-f]{{16}}\.[a-z]+$")


def upload(folder: Path, storage: ObjectStorage) -> tuple[int, int]:
    """Upload every valid file under folder. Returns (uploaded, skipped)."""
    uploaded = skipped = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        key = path.relative_to(folder).as_posix()
        content_type = CONTENT_TYPES.get(path.suffix)
        if not KEY_PATTERN.match(key) or content_type is None:
            skipped += 1
            continue
        storage.put(key, path.read_bytes(), content_type)
        uploaded += 1
    return uploaded, skipped


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m scripts.upload_storage <folder>")
    settings = get_settings()
    if settings.storage_backend != "s3":
        sys.exit("STORAGE_BACKEND must be s3 (this script only uploads to the bucket)")
    uploaded, skipped = upload(Path(sys.argv[1]), make_storage(settings))
    print(f"uploaded {uploaded} files to s3://{settings.s3_bucket}; skipped {skipped}")


if __name__ == "__main__":
    main()
