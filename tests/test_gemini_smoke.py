"""ONE real Gemini call (M4 criterion 5). Opt-in only, and only after the user approves it:

    uv run pytest -m cloud tests/test_gemini_smoke.py -s

Excluded from routine runs (pyproject addopts: -m "not cloud"); skipped without GOOGLE_API_KEY.
Sends two synthetic, public sentences, never tenant data. Expected cost: one request of a few
hundred input tokens and < 200 output tokens (fractions of a cent on paid pricing; the free tier
costs nothing).
"""

import uuid

import pytest

from backend.config import get_settings
from backend.rag.citations import validate_answer
from backend.rag.llm import make_chat_model
from backend.rag.prompt import build_messages, source_labels
from backend.retrieval.hits import ChunkHit
from backend.retrieval.service import RankedChunk

pytestmark = pytest.mark.cloud


def chunk(rank: int, title: str, text: str) -> RankedChunk:
    hit = ChunkHit(uuid.uuid4(), uuid.uuid4(), f"smoke-{rank}", None, title, None, None, text, 0.0)
    return RankedChunk(rank, hit, 0.0, None, rank, 0.8)


def test_one_real_gemini_answer_is_valid_json_with_supplied_citations() -> None:
    settings = get_settings()
    key = settings.google_api_key
    if key is None or not key.get_secret_value().strip():
        pytest.skip("GOOGLE_API_KEY not set")

    context = [
        chunk(
            1,
            "Deployment spaces",
            "To deploy a model, promote it from a project to a "
            "deployment space, then create an online deployment.",
        ),
        chunk(2, "API keys", "Rotate API keys every 90 days on the Access page."),
    ]
    reply = make_chat_model(settings).invoke(build_messages("How do I deploy a model?", context))
    result = validate_answer(reply.text, source_labels(context))

    print(f"\nmodel={settings.gemini_model} usage={reply.usage_metadata}")
    print(f"answer={result.answer!r} reason={result.abstain_reason}")
    assert result.abstain_reason is None, reply.text
    assert context[0].hit.chunk_id in result.cited_chunk_ids
