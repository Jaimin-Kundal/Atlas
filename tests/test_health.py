"""GET /health (M1 acceptance criterion 1, in-process part; the Compose part is checked live)."""

import re

from fastapi.testclient import TestClient


def test_health_reports_database_and_pgvector(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert re.fullmatch(r"\d+\.\d+\.\d+", body["pgvector"])


def test_health_needs_no_token(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
