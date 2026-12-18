# Backend image (api, worker, migrate). Build context is the repository root:
#   docker compose -f infra/compose.yaml build
# Multi-arch: python:3.12-slim and the uv image are published for amd64 and arm64 (ADR-010).

FROM ghcr.io/astral-sh/uv:0.13.0 AS uv

FROM python:3.12-slim

# The container user's uid. 1000 matches the usual first Linux user (and Ubuntu's default user on
# EC2), so files in the bind-mounted data/ folder stay writable for both container and host.
ARG APP_UID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MODEL_DIR=/opt/models \
    HF_HUB_DISABLE_TELEMETRY=1

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first (cached layer), exactly as pinned in uv.lock; no dev or data tools.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

# Embedding model baked in at its pinned revision (ADR-002): containers never download at runtime.
COPY backend/ingestion/model_files.py /tmp/model_files.py
RUN python /tmp/model_files.py && rm /tmp/model_files.py
ENV HF_HUB_OFFLINE=1

COPY alembic.ini ./
COPY backend ./backend
COPY scripts ./scripts

RUN useradd --system --uid "${APP_UID}" --no-create-home atlas
USER atlas

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
