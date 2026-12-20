"""FastAPI application entry point: `uvicorn backend.main:app`."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.api import auth, documents, health, jobs, retrieve, search, workspace
from backend.api.limits import MaxBodySizeMiddleware
from backend.config import get_settings
from backend.rag.llm import GenerationNotConfiguredError


def create_app() -> FastAPI:
    app = FastAPI(title="Atlas", version="0.1.0")
    settings = get_settings()
    app.add_middleware(
        MaxBodySizeMiddleware,
        max_bytes=settings.max_upload_bytes,
        max_other_bytes=settings.max_json_body_bytes,
    )
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(jobs.router)
    app.include_router(retrieve.router)
    app.include_router(search.router)
    app.include_router(workspace.router)
    app.add_exception_handler(GenerationNotConfiguredError, _generation_not_configured)
    return app


async def _generation_not_configured(request: Request, exc: Exception) -> JSONResponse:
    # Retrieval keeps working without a Gemini key; only answers are unavailable.
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "answer generation is not configured"},
    )


app = create_app()
