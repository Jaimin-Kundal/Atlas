# Atlas: development instructions for Claude Code

Atlas is a multi-tenant enterprise RAG MVP (portfolio project). The reference spec is
docs/MVP_PLAN.md, the milestone plan is docs/IMPLEMENTATION_PLAN.md, and decisions are logged in
docs/DECISIONS.md. Read all three before starting any milestone. Where MVP_PLAN.md and
DECISIONS.md disagree, DECISIONS.md wins (e.g. Gemini instead of Bedrock, bge-small instead of Titan).

## Scope guardrails (v0.1)
- Stay inside the MVP scope in docs/MVP_PLAN.md. Anything else goes to "Future" in
  IMPLEMENTATION_PLAN.md and is not built.
- Use LangChain (Document, RecursiveCharacterTextSplitter, Embeddings interface, prompt templates,
  chat model) and LangGraph (StateGraph for the query workflow) explicitly.
- Do NOT add autonomous agents, Redis, Kubernetes, microservices, managed RAG services (Bedrock
  Knowledge Bases, Vertex AI Search, Gemini File Search), opaque end-to-end RAG chains, OpenSearch,
  RDS, NAT gateways, load balancers, ECS or EKS.
- We write and own: SQL, RRF, tenant checks, evidence policy, citation validation, metrics.

## Fixed technical choices (change only through a new ADR in docs/DECISIONS.md)
- Backend: Python 3.12 (managed by uv), FastAPI, Pydantic v2, SQLAlchemy 2.x (sync) + psycopg 3,
  Alembic. Pinned in uv.lock.
- DB: PostgreSQL 17 + pgvector (image pgvector/pgvector:pg17). FTS = generated tsvector + GIN,
  queried with websearch_to_tsquery + ts_rank_cd (this is NOT BM25; never call it that).
- Embeddings: BAAI/bge-small-en-v1.5, 384 dims, L2-normalized, local CPU inference via fastembed
  (ONNX) wrapped in a LangChain Embeddings class. Model name, revision and dimension live in
  config; changing any of them requires a full reindex. Queries use the BGE query instruction
  prefix; passages do not.
- Chunking: token-aware with the bge tokenizer; target 350–450 tokens, overlap 50, hard ceiling
  510 tokens (model max 512). Never silently truncate; count and report truncations.
- Generation: Google Gemini API via langchain-google-genai (ChatGoogleGenerativeAI), behind a
  small adapter. Model name, temperature and token limits live in config (a low-cost Flash-tier
  model, verified at M4). API key only from the GOOGLE_API_KEY env var. Fake chat model in tests.
  No real Gemini call without user approval (see Approvals).
- Frontend: React + Vite + TypeScript + Tailwind, built to static files and served by Caddy.
- Infra: Docker Compose (db, api, worker, caddy). Single host. Images must build for amd64 and
  arm64.

## Security invariants (never break; each has a test)
- Tenant (organization_id) comes ONLY from the verified JWT and the DB user record, never from
  request bodies, query params or headers.
- Every repository/query function that touches documents, chunks, jobs or sources takes a
  required TenantContext and filters by organization_id in SQL. No unscoped query helpers.
- Cross-tenant access returns 404 (not 403) so that IDs do not leak.
- Passwords: Argon2id. JWT: HS256, short expiry, secret from env.
- Uploads are admin-only, size-limited and type-allow-listed. S3 stays private; source URLs are
  signed only after the authorization check.
- Retrieved source text is untrusted. It never changes instructions, and citation IDs are
  validated against the chunk IDs actually supplied to the model.
- Never commit secrets (GOOGLE_API_KEY, JWT secret, DB password, AWS keys). .env stays
  git-ignored; .env.example has placeholders only. Never log or echo the API key.
- Only chunks from the caller's own tenant are ever sent to Gemini.

## Workflow rules
1. Before edits: propose the approach, files, alternatives considered, acceptance tests and
   trade-offs, then wait for approval. One milestone (or a sub-step of one) at a time.
2. Work on a feature branch per milestone (m1-foundation, m2-ingestion, ...). Commit only when the
   user asks; propose meaningful commit messages.
3. After edits: run the tests and linters, report the REAL output (failures included), explain
   the code paths and their complexity, record limitations, update docs (README, ARCHITECTURE,
   DECISIONS). Code explanations go in docs/WALKTHROUGH.md (one section per milestone, kept
   current); evidence goes in docs/milestones/.
4. A milestone is done only when every acceptance criterion in IMPLEMENTATION_PLAN.md is shown to
   pass, with command output as evidence.
5. Never fabricate benchmarks, timings or metrics, or claim a feature is implemented when it isn't.
   Unmeasured numbers are written "not measured".
6. User-owned modules (RRF, tenant-filtered SQL, evaluation metrics): keep them small and readable,
   walk the user through them line by line, and ask the user to record their review in
   DECISIONS.md.

## Approvals required (ask explicitly every time; approval does not carry over)
- Creating, modifying or deleting ANY AWS resource (EC2, EBS, S3, IAM, Route 53, Budgets, ...)
  or any paid service.
- AWS stays on the Free plan (ADR-011): only free-plan-eligible resources (t3.small per ADR-024, gp3, S3,
  Budgets); never anything that upgrades the account to Paid (AWS Organizations, Control Tower,
  Partner Network, Savings Plans/Reserved Instances, Marketplace offers). No ECR, Route 53,
  NAT gateway, load balancer or CloudWatch Logs agent. State the expected credit cost before
  asking for approval.
- Any real Gemini/LLM API call, including smoke tests and benchmark runs.
- Adding a dependency that is not in the plan, or changing a fixed technical choice.
- Destructive operations (dropping DB volumes, force-push, deleting data).

## Commands (kept current as the project grows)
All Python commands run from the repository root (one uv project for backend/, scripts/, tests/).
- First-time secrets: `uv run python -m scripts.init_env` (the user runs this; never read .env)
- Start the stack: `docker compose -f infra/compose.yaml up -d --build`
- Seed demo accounts: `uv run python -m scripts.seed_demo`
- Import the IBM smoke set: `uv run --group data python -m scripts.import_datasets ibm`
  (`datasets` is in the `data` group, host only)
- Index queued jobs on the host: `uv run python -m backend.workers.ingest --until-empty`
- Re-index after a chunking/model change: `uv run python -m scripts.reindex --org <slug> | --all`
- Import the benchmark corpus: `... import_datasets ibm --sample all` and `... wix --sample bench`
- Calibrate the evidence threshold (IBM train + Wix dev only, no LLM):
  `uv run --group data python -m scripts.calibrate_evidence` (`POSTGRES_DB=atlas_bench` for the
  full corpus)
- Benchmark (no LLM): `uv run --group data python -m evaluation.benchmark [--split tuning]`
- Reproduce M6 from scratch (drops/recreates atlas_bench only, ~19 min):
  `uv run --group data python -m evaluation.reproduce --tuning`
- Tests (needs the Compose db): `uv run pytest` (the `cloud` marker is excluded by default)
- Real Gemini smoke test, ONLY after explicit approval: `uv run pytest -m cloud -s`
- Lint/type-check: `uv run ruff check . && uv run ruff format --check . && uv run mypy backend scripts tests evaluation`
- Migrations (host): `uv run alembic upgrade head` (Compose runs them via the `migrate` service)
- New migrations are hand-written; `tests/test_migrations.py` fails if models and migrations drift.
- Deploy (M8; every run needs approval): build `atlas-backend:prod` + `frontend/dist` +
  `infra/deploy/dump_db.sh`, then `infra/deploy/ship.sh ubuntu@<elastic-ip>`; on the server
  `~/atlas/infra/deploy/prod.sh up -d` (settings in `~/atlas/prod.env`, created once by
  `make_prod_env.sh`; originals go to S3 with `python -m scripts.upload_storage <folder>`)
- Frontend: `cd frontend && npm run dev | npm run build | npm run lint | npm test`
  (Compose's `caddy` serves `frontend/dist` on http://localhost:8080 and proxies `/api/*`)

## Testing conventions
- Tests run against a real Postgres+pgvector test database (atlas_test), not SQLite.
- Gemini is always faked in routine tests; S3 is mocked with moto. Real-API smoke tests are
  opt-in (pytest -m cloud) and need approval.
- Tenant-isolation tests use synthetic canary documents per tenant and cover every search mode,
  every document/job/source endpoint, and prompt-injection text.
