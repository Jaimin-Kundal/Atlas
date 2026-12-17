# Atlas

Multi-tenant enterprise knowledge retrieval (RAG) MVP: hybrid keyword + semantic search with
citations over public IBM and Wix documentation, built with FastAPI, PostgreSQL + pgvector,
LangChain and LangGraph.

> **Status: Milestone 1 (foundation).** Login, tenant-scoped data model and health check work.
> Ingestion, search, answers and the UI are not built yet. See `docs/IMPLEMENTATION_PLAN.md`.

## Quick start (local)

Requirements: Docker with Compose, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # Python 3.12 env with pinned dependencies
uv run python -m scripts.init_env          # creates .env with random secrets (never committed)
docker compose -f infra/compose.yaml up -d --build   # db + migrations + api on 127.0.0.1:8000
uv run python -m scripts.seed_demo         # two demo workspaces, admin + read-only member each
curl http://127.0.0.1:8000/health
```

Demo accounts: `admin@ibm-demo.atlas.local`, `member@ibm-demo.atlas.local`,
`admin@wix-demo.atlas.local`, `member@wix-demo.atlas.local`. Passwords are the
`SEED_*_PASSWORD` values in your `.env`.

## Development

```bash
uv run pytest                               # needs the Compose db running (uses atlas_test)
uv run ruff check . && uv run ruff format --check . && uv run mypy backend scripts tests
```

## Documentation

- `docs/MVP_PLAN.md`: reference specification
- `docs/IMPLEMENTATION_PLAN.md`: milestones and acceptance criteria
- `docs/DECISIONS.md`: architecture decision log
- `LICENSES.md`: data and model attribution
