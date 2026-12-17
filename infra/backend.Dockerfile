# Backend image (api, migrate; later the worker). Build context is the repository root:
#   docker compose -f infra/compose.yaml build
# Multi-arch: python:3.12-slim and the uv image are published for amd64 and arm64 (ADR-010).

FROM ghcr.io/astral-sh/uv:0.13.0 AS uv

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first (cached layer), exactly as pinned in uv.lock; no dev tools in the image.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY alembic.ini ./
COPY backend ./backend
COPY scripts ./scripts

# Run as an unprivileged user.
RUN useradd --system --uid 10001 --no-create-home atlas
USER atlas

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
