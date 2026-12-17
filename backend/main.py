"""FastAPI application entry point: `uvicorn backend.main:app`."""

from fastapi import FastAPI

from backend.api import auth, documents, health


def create_app() -> FastAPI:
    app = FastAPI(title="Atlas", version="0.1.0")
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    return app


app = create_app()
