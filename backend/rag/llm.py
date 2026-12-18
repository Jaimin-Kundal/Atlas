"""The only place a real chat model is created: Gemini via langchain-google-genai (ADR-009/017).

Everything else depends on LangChain's BaseChatModel interface, so tests pass a fake model and
nothing in the test suite can reach Google.
"""

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import Settings
from backend.rag.citations import AnswerPayload


class GenerationNotConfiguredError(RuntimeError):
    """GOOGLE_API_KEY is missing or empty."""


def make_chat_model(settings: Settings) -> BaseChatModel:
    key = settings.google_api_key
    if key is None or not key.get_secret_value().strip():
        raise GenerationNotConfiguredError("GOOGLE_API_KEY is not set")
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=key,  # SecretStr: never printed in reprs or logs
        temperature=settings.gemini_temperature,
        max_output_tokens=settings.gemini_max_output_tokens,
        thinking_level=settings.gemini_thinking_level,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
        # Ask Gemini for JSON matching the payload schema. We still parse and validate the
        # output ourselves (citations.validate_answer); a parse failure becomes an abstention.
        response_mime_type="application/json",
        response_schema=AnswerPayload.model_json_schema(),
    )
