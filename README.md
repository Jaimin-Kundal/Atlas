# Atlas

Multi-tenant enterprise knowledge retrieval (RAG) MVP: hybrid keyword + semantic search with
citations over public IBM and Wix documentation, built with FastAPI, PostgreSQL + pgvector,
LangChain and LangGraph.

> **Status: Milestone 8 (release), live at https://atlas-demo.duckdns.org.** Everything through M6 (tenant-safe auth and data,
> uploads, indexing, keyword/semantic/hybrid retrieval, cited answers or abstentions via Gemini,
> quotas, an access matrix for every route, the full corpus and a reproducible benchmark), plus a
> web UI: search with citations, documents, and a retrieval playground. The final live checks
> (M8.4) are still open.
> See `docs/IMPLEMENTATION_PLAN.md` and `docs/milestones/`.

## Quick start (local)

Requirements: Docker with Compose, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # Python 3.12 env with pinned dependencies
uv run python -m scripts.init_env          # creates .env with random secrets (never committed)
docker compose -f infra/compose.yaml up -d --build   # db + migrations + api on 127.0.0.1:8000
uv run python -m scripts.seed_demo         # two demo workspaces, admin + read-only member each
curl http://127.0.0.1:8000/health
```

The stack runs `db`, `migrate`, `api`, `worker` and `caddy`. The embedding model
(`BAAI/bge-small-en-v1.5`, pinned revision) is baked into the image at build time.

## Web UI

Requirements: Node 24 / npm 11.

```bash
cd frontend && npm ci && npm run build && cd ..   # Caddy serves frontend/dist
docker compose -f infra/compose.yaml up -d         # then open http://localhost:8080
```

Caddy serves the built app and forwards `/api/*` to the API on the same origin. For UI work with
hot reload, run `cd frontend && npm run dev` (http://localhost:5173, proxies `/api` to
`127.0.0.1:8000`). Screens: **Search** (answer, clickable citations, passages, abstention
reasons), **Documents** (status, details, provenance; upload and delete for admins), **Retrieval
playground** (keyword, semantic and hybrid side by side with measured timings, plus this
workspace's M6 benchmark; never calls Gemini). Only Search calls Gemini: one call per question.

Demo accounts: `admin@ibm-demo.atlas.local`, `member@ibm-demo.atlas.local`,
`admin@wix-demo.atlas.local`, `member@wix-demo.atlas.local`. Passwords are the
`SEED_*_PASSWORD` values in your `.env`.

**Public demo access (ADR-025):** with `DEMO_LOGIN_ENABLED=true` (set in
`infra/compose.prod.yaml`, off locally) the login page lets anyone enter a demo workspace as its
read-only member, without a password. Visitors share that account, so their limits are counted
per IP address: 10 searches a day and 30 retrievals a minute. The IP is stored only as a
short-lived counter key, for about two days.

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
| `POST /auth/login` | anyone | returns a short-lived bearer token; 10 logins per IP per minute |
| `GET /auth/demo`, `POST /auth/demo` | anyone | list / enter the public demo workspaces, if enabled |
| `GET /documents`, `GET /documents/{id}` | members | own workspace only |
| `POST /documents`, `DELETE /documents/{id}` | admins | PDF/TXT/MD/HTML, 10 MB |
| `GET /documents/{id}/source` | members | a 5-minute signed link to the stored original |
| `GET /jobs/{id}` | members | ingestion status |
| `POST /retrieve` | members | ranked passages, no LLM; 30 per user (demo: per IP) per minute |
| `POST /search` | members | cited answer or abstention; 30 per user (demo: 10 per IP) and 300 in total per day |
| `GET /workspace` | members | name, document counts, dataset snapshot, upload limits |
| `GET /benchmark` | members | this workspace's latest M6 test-split results, or "not measured" |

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

## Benchmark

Retrieval quality on held-out questions (document level, 30 test questions per workspace, 95%
bootstrap interval in brackets; laptop CPU). Full tables and per-query results:
`docs/milestones/M6_benchmark.md` and `evaluation/results/`.

| Workspace | Method | Recall@5 | MRR@10 | nDCG@10 | P50 ms |
|---|---|---|---|---|---|
| IBM | keyword | 0.733 [0.57, 0.90] | 0.607 [0.44, 0.75] | 0.647 [0.48, 0.78] | 2.9 |
| IBM | semantic | 0.967 [0.90, 1.00] | 0.843 [0.73, 0.94] | 0.874 [0.78, 0.95] | 67.7 |
| IBM | hybrid | 1.000 [1.00, 1.00] | 0.861 [0.75, 0.96] | 0.894 [0.81, 0.97] | 80.0 |
| Wix | keyword | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 2.4 |
| Wix | semantic | 0.883 [0.77, 0.97] | 0.819 [0.70, 0.92] | 0.806 [0.71, 0.89] | 46.3 |
| Wix | hybrid | 0.883 [0.77, 0.97] | 0.789 [0.66, 0.91] | 0.783 [0.68, 0.87] | 46.8 |

Keyword search requires every query term in one passage, so the long, conversational Wix
questions almost never match; that is a property of the method, measured, not a bug.
Reproduce everything from an empty database with
`uv run --group data python -m evaluation.reproduce --tuning` (~19 min; it uses its own
`atlas_bench` database).

## Development

```bash
uv run pytest                               # needs the Compose db running (uses atlas_test)
uv run ruff check . && uv run ruff format --check . && uv run mypy backend scripts tests evaluation
cd frontend && npm run build && npm run lint && npm test
```

## Documentation

- `docs/MVP_PLAN.md`: reference specification
- `docs/IMPLEMENTATION_PLAN.md`: milestones and acceptance criteria
- `docs/DECISIONS.md`: architecture decision log
- `docs/WALKTHROUGH.md`: how the code works, file by file, per milestone
- `docs/milestones/`: acceptance evidence per milestone
- `LICENSES.md`: data and model attribution
