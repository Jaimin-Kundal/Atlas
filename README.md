# Atlas

Multi-tenant enterprise knowledge retrieval (RAG) MVP: hybrid keyword + semantic search with
citations over public IBM and Wix documentation, built with FastAPI, PostgreSQL + pgvector,
LangChain and LangGraph.

> **Status: Milestone 3 (retrieval).** Login, tenant-scoped data model, admin uploads, dataset
> import, the indexing worker (parse → token-aware chunks → bge-small embeddings) and retrieval
> (keyword FTS, exact vector search, hybrid RRF) via `POST /retrieve` work. LLM answers and the
> UI are not built yet. See `docs/IMPLEMENTATION_PLAN.md` and `docs/milestones/`.

## Quick start (local)

Requirements: Docker with Compose, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # Python 3.12 env with pinned dependencies
uv run python -m scripts.init_env          # creates .env with random secrets (never committed)
docker compose -f infra/compose.yaml up -d --build   # db + migrations + api on 127.0.0.1:8000
uv run python -m scripts.seed_demo         # two demo workspaces, admin + read-only member each
curl http://127.0.0.1:8000/health
```

The stack runs `db`, `migrate`, `api` and `worker`. The embedding model
(`BAAI/bge-small-en-v1.5`, pinned revision) is baked into the image at build time.

Demo accounts: `admin@ibm-demo.atlas.local`, `member@ibm-demo.atlas.local`,
`admin@wix-demo.atlas.local`, `member@wix-demo.atlas.local`. Passwords are the
`SEED_*_PASSWORD` values in your `.env`.

## Index the demo data

```bash
# `datasets` lives in the `data` group: host only, not in the Docker image
uv run --group data python -m scripts.inspect_datasets  # records real schemas to evaluation/manifests/
uv run --group data python -m scripts.import_datasets ibm   # 50-document IBM smoke set → queued jobs
uv run python -m backend.workers.ingest --until-empty  # or let the Compose worker pick them up
uv run python -m scripts.reindex --org ibm-demo        # after a chunking or model change
```

Re-importing unchanged documents creates nothing (content-hash dedup). Admins can also upload
PDF, TXT, Markdown or HTML files (10 MB limit) with `POST /documents` and poll `GET /jobs/{id}`.

## Search (no LLM yet)

```bash
TOKEN=...   # access_token from POST /auth/login
curl -s http://127.0.0.1:8000/retrieve -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query": "connect to cloud object storage", "method": "hybrid", "top_k": 5}'
```

`method` is `keyword` (PostgreSQL full-text search, not BM25), `semantic` (bge-small + pgvector,
exact cosine) or `hybrid` (Reciprocal Rank Fusion of both). Each result has its source, page or
section, an excerpt, its rank in each list, and measured per-stage timings.

## Development

```bash
uv run pytest                               # needs the Compose db running (uses atlas_test)
uv run ruff check . && uv run ruff format --check . && uv run mypy backend scripts tests
```

## Documentation

- `docs/MVP_PLAN.md`: reference specification
- `docs/IMPLEMENTATION_PLAN.md`: milestones and acceptance criteria
- `docs/DECISIONS.md`: architecture decision log
- `docs/WALKTHROUGH.md`: how the code works, file by file, per milestone
- `docs/milestones/`: acceptance evidence per milestone
- `LICENSES.md`: data and model attribution
