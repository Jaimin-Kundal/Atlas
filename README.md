# Atlas

Multi-tenant enterprise knowledge retrieval (RAG) MVP: hybrid keyword + semantic search with
citations over public IBM and Wix documentation, built with FastAPI, PostgreSQL + pgvector,
LangChain and LangGraph.

> **Status: Milestone 5 (security).** Login, tenant-scoped data model, admin uploads and
> deletes, signed source links, dataset import, the indexing worker, retrieval (keyword FTS,
> exact vector search, hybrid RRF) via `POST /retrieve`, cited answers or explicit abstentions
> via `POST /search` (LangGraph over Gemini), per-user and global quotas, and a tested access
> matrix for every route work. The UI is not built yet. See `docs/IMPLEMENTATION_PLAN.md` and `docs/milestones/`.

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

## Search without an LLM

```bash
TOKEN=...   # access_token from POST /auth/login
curl -s http://127.0.0.1:8000/retrieve -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query": "connect to cloud object storage", "method": "hybrid", "top_k": 5}'
```

`method` is `keyword` (PostgreSQL full-text search, not BM25), `semantic` (bge-small + pgvector,
exact cosine) or `hybrid` (Reciprocal Rank Fusion of both). Each result has its source, page or
section, an excerpt, its rank in each list, and measured per-stage timings.

## API

| Route | Who | Notes |
|---|---|---|
| `POST /auth/login` | anyone | returns a short-lived bearer token |
| `GET /documents`, `GET /documents/{id}` | members | own workspace only |
| `POST /documents`, `DELETE /documents/{id}` | admins | PDF/TXT/MD/HTML, 10 MB |
| `GET /documents/{id}/source` | members | a 5-minute signed link to the stored original |
| `GET /jobs/{id}` | members | ingestion status |
| `POST /retrieve` | members | ranked passages, no LLM; 30 per user per minute |
| `POST /search` | members | cited answer or abstention; 30 per user and 300 in total per day |

Another workspace's IDs always answer 404. Over-quota requests get 429 with `Retry-After`.

## Answers (Gemini)

Put your own key in `.env` as `GOOGLE_API_KEY=...` (never commit it), then restart the stack.
Without a key, `POST /search` answers 503 and everything else keeps working.

```bash
curl -s http://127.0.0.1:8000/search -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query": "How do I move assets into a deployment space?", "method": "hybrid"}'
```

The response is either an answer whose `[S1]`-style citations are checked against the sources it
was given, or `"abstained": true` with a reason (for example `low_similarity`: the question
looked unrelated to the documents, so the model was not called). Generation uses Google Gemini
(`gemini-3.5-flash-lite`), not Amazon Bedrock. Only the caller's own workspace's passages are
sent to it, and the demo corpus is public documentation.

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
