"""FastAPI application entry point: `uvicorn backend.main:app`."""

from fastapi import FastAPI

from backend.api import auth, documents, health, jobs, retrieve
from backend.api.limits import MaxBodySizeMiddleware
from backend.config import get_settings


def create_app() -> FastAPI:
    app = FastAPI(title="Atlas", version="0.1.0")
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=get_settings().max_upload_bytes)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(jobs.router)
    app.include_router(retrieve.router)
    return app


app = create_app()
