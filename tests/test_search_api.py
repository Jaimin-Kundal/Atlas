"""POST /search over HTTP with a fake chat model, and the Gemini adapter (no network)."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.api.deps import get_query_graph, get_query_token_counter
from backend.auth.security import create_access_token, hash_password
from backend.config import Settings
from backend.database.models import Chunk, Document, Organization, Role, User
from backend.database.session import get_db
from backend.ingestion.tokens import BgeTokenCounter
from backend.main import create_app
from backend.rag.graph import build_query_graph
from backend.rag.llm import GenerationNotConfiguredError, make_chat_model
from backend.rag.nodes import GraphDeps
from tests.fakes import FakeEmbeddings, ScriptedChatModel, answer_json

Sessions = sessionmaker[Session]
CANARY = "CANARY-VT19 board minutes"


@pytest.fixture
def chat() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture
def users(committed_sessions: Sessions) -> dict[str, User]:
    """Committed, because the graph's own sessions must see the chunks."""
    with committed_sessions() as db:
        made: dict[str, User] = {}
        for name, text in (("a", CANARY), ("b", "Board games night every Friday.")):
            org = Organization(slug=f"{name}-{uuid.uuid4().hex[:6]}", name=name)
            db.add(org)
            db.flush()
            doc = Document(organization_id=org.id, source_id=f"{name}-doc", title=f"{name} doc")
            db.add(doc)
            db.flush()
            db.add(
                Chunk(
                    organization_id=org.id,
                    document_id=doc.id,
                    chunk_index=0,
                    text=text,
                    page=2,
                    token_count=3,
                    embedding=FakeEmbeddings().embed_documents([text])[0],
                )
            )
            user = User(
                organization_id=org.id,
                email=f"member@{org.slug}.test",
                role=Role.MEMBER.value,
                password_hash=hash_password("unused-password-123"),
            )
            db.add(user)
            made[name] = user
        db.commit()
        return made


@pytest.fixture
def api(
    committed_sessions: Sessions, chat: ScriptedChatModel, tokenizer_path: Path
) -> Iterator[TestClient]:
    app = create_app()

    def db_session() -> Iterator[Session]:
        with committed_sessions() as db:
            yield db

    graph = build_query_graph(
        GraphDeps(committed_sessions, FakeEmbeddings(), chat, min_similarity=0.1)
    )
    counter = BgeTokenCounter(tokenizer_path)
    app.dependency_overrides[get_db] = db_session
    app.dependency_overrides[get_query_graph] = lambda: graph
    app.dependency_overrides[get_query_token_counter] = lambda: counter
    with TestClient(app) as client:
        yield client


def header(settings: Settings, user: User) -> dict[str, str]:
    token = create_access_token(settings, user_id=user.id, organization_id=user.organization_id)
    return {"Authorization": f"Bearer {token}"}


def test_requires_authentication(api: TestClient) -> None:
    assert api.post("/search", json={"query": "x"}).status_code == 401


def test_cited_answer_with_sources(
    api: TestClient, users: dict[str, User], chat: ScriptedChatModel, settings: Settings
) -> None:
    chat.replies.append(answer_json("The minutes are confidential [S1].", ["S1"]))
    response = api.post("/search", json={"query": CANARY}, headers=header(settings, users["a"]))
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is False and body["abstain_reason"] is None
    assert body["answer"] == "The minutes are confidential [S1]."
    (citation,) = body["citations"]
    assert (citation["label"], citation["source_id"], citation["page"]) == ("S1", "a-doc", 2)
    assert body["sources"][0]["chunk_id"] == citation["chunk_id"]
    assert body["model"] == settings.gemini_model
    assert body["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert body["evidence"] == "keyword_match"
    assert body["timings"]["total_ms"] > 0 and body["timings"]["generate_ms"] >= 0


def test_abstention_is_explicit_and_skips_the_model(
    api: TestClient, users: dict[str, User], chat: ScriptedChatModel, settings: Settings
) -> None:
    response = api.post(
        "/search", json={"query": "zebra xylophone"}, headers=header(settings, users["a"])
    )
    body = response.json()
    assert body["abstained"] is True and body["answer"] == "" and body["citations"] == []
    assert body["abstain_reason"] in {"no_results", "low_similarity"}
    assert body["model"] is None and body["usage"] is None
    assert chat.calls == []


def test_invented_citation_is_never_shown(
    api: TestClient, users: dict[str, User], chat: ScriptedChatModel, settings: Settings
) -> None:
    chat.replies.append(answer_json("Made up [S3].", ["S3"]))
    body = api.post("/search", json={"query": CANARY}, headers=header(settings, users["a"])).json()
    assert body["abstained"] is True and body["abstain_reason"] == "invalid_citation"
    assert body["answer"] == "" and body["citations"] == []


@pytest.mark.parametrize("method", ["keyword", "semantic", "hybrid"])
def test_other_tenant_canary_never_reaches_model_or_response(
    api: TestClient,
    users: dict[str, User],
    chat: ScriptedChatModel,
    settings: Settings,
    method: str,
) -> None:
    chat.replies.append(answer_json("Board games on Friday [S1].", ["S1"]))
    response = api.post(
        "/search", json={"query": CANARY, "method": method}, headers=header(settings, users["b"])
    )
    body = response.json()
    assert all(s["source_id"] == "b-doc" for s in body["sources"])
    assert "CANARY" not in str(body["sources"]) + str(body["citations"]) + body["answer"]
    for call in chat.calls:
        assert "CANARY" not in str(call[1].content).split("Question:")[0]


def test_organization_cannot_be_chosen_in_the_body(
    api: TestClient, users: dict[str, User], settings: Settings, committed_sessions: Sessions
) -> None:
    with committed_sessions() as db:
        org_a = db.scalars(select(User.organization_id).where(User.id == users["a"].id)).one()
    response = api.post(
        "/search",
        json={"query": CANARY, "organization_id": str(org_a)},
        headers=header(settings, users["b"]),
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload", [{"query": " "}, {"query": "x", "top_k": 11}, {"query": "#" * 1000}]
)
def test_invalid_requests_are_rejected(
    api: TestClient, users: dict[str, User], settings: Settings, payload: dict[str, object]
) -> None:
    headers = header(settings, users["a"])
    assert api.post("/search", json=payload, headers=headers).status_code == 422


def test_without_a_gemini_key_search_is_503_and_retrieve_still_works(
    users: dict[str, User], settings: Settings, committed_sessions: Sessions, tokenizer_path: Path
) -> None:
    app = create_app()

    def no_key() -> None:
        raise GenerationNotConfiguredError("GOOGLE_API_KEY is not set")

    def db_session() -> Iterator[Session]:
        with committed_sessions() as db:
            yield db

    app.dependency_overrides[get_query_graph] = no_key
    app.dependency_overrides[get_db] = db_session
    counter = BgeTokenCounter(tokenizer_path)
    app.dependency_overrides[get_query_token_counter] = lambda: counter
    with TestClient(app) as client:
        headers = header(settings, users["a"])
        search = client.post("/search", json={"query": "x"}, headers=headers)
        retrieve = client.post(
            "/retrieve", json={"query": "x", "method": "keyword"}, headers=headers
        )
    assert search.status_code == 503
    assert search.json() == {"detail": "answer generation is not configured"}
    assert retrieve.status_code == 200


# ---------- the Gemini adapter, built offline ----------


@pytest.mark.parametrize("key", [None, "", "   "])
def test_adapter_refuses_to_start_without_a_key(settings: Settings, key: str | None) -> None:
    configured = settings.model_copy(
        update={"google_api_key": SecretStr(key) if key is not None else None}
    )
    with pytest.raises(GenerationNotConfiguredError):
        make_chat_model(configured)


def test_adapter_uses_configured_model_and_never_exposes_the_key(settings: Settings) -> None:
    fake_key = "AIza-test-not-a-real-key-0000000000000"
    configured = settings.model_copy(update={"google_api_key": SecretStr(fake_key)})
    model = make_chat_model(configured)
    assert model.model == settings.gemini_model  # type: ignore[attr-defined]
    assert model.temperature == settings.gemini_temperature  # type: ignore[attr-defined]
    assert model.response_mime_type == "application/json"  # type: ignore[attr-defined]
    assert fake_key not in repr(model) and fake_key not in str(model)
