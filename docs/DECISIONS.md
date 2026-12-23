# Architecture decision log

Each entry records a decision, why it was made, and what it costs. Status is **Accepted** unless
noted. A change to any of these needs a new ADR that supersedes the old one, never a silent edit.
The modules I own by hand (RRF, tenant SQL, metrics) also get a "Reviewed" entry here once I
have reviewed them.

---

## ADR-001: Modular monolith + one ingestion worker on a single host
- **Decision:** one FastAPI process (API, retrieval, LangGraph) and one Python worker process,
  sharing PostgreSQL, run with Docker Compose on one machine.
- **Why:** the MVP scope (two demo tenants, ~2k documents, low traffic) needs nothing more. A
  separate worker keeps slow embedding work out of request latency.
- **Cost:** no high availability; one instance failure takes the demo down (the demo video is the
  fallback). Scaling is future work (v0.5).

## ADR-002: Embeddings with BAAI/bge-small-en-v1.5, 384-d, local CPU inference via fastembed
- **Decision:** use bge-small-en-v1.5 for the whole project, including the live demo,
  instead of Bedrock Titan Text Embeddings V2 (512-d).
- **How:** fastembed (ONNX Runtime) wrapped in a small LangChain `Embeddings` subclass;
  L2-normalized vectors; the BGE query instruction prefix on queries only; model revision pinned
  and baked into the Docker image.
- **Why:** free, offline, deterministic, no cloud account needed for retrieval. fastembed avoids
  PyTorch, which keeps the image roughly 1–2 GB smaller, which matters on the 2 GiB t4g.small (ADR-011).
- **Cost:** retrieval quality is likely lower than larger embedding models (to be measured, not
  assumed). Embedding CPU load lands on our own host. Changing model, revision or dimension
  requires a full reindex.

## ADR-003: Chunks of 350–450 bge tokens, overlap 50, hard ceiling 510
- **Decision:** token-aware `RecursiveCharacterTextSplitter` whose length function uses the bge
  tokenizer.
- **Why:** bge-small truncates input at 512 tokens. The reference plan's 400–600 would silently
  drop the tail of large chunks, which then could never be retrieved by meaning.
- **Cost:** more, smaller chunks. Truncations are counted and reported, never silent.

## ADR-004: Sync SQLAlchemy 2.0 + psycopg 3, sync FastAPI endpoints
- **Why:** simpler transactions and `FOR UPDATE SKIP LOCKED` job claiming; embedding is CPU-bound,
  so async brings no gain; LangGraph runs parallel branches in threads, each with its own session.
- **Cost:** throughput is bounded by the threadpool, which is fine at demo scale.

## ADR-005: One organization per user; roles admin and member
- **Why:** the demo needs exactly one active tenant per login. Demo accounts are read-only
  members.
- **Cost:** no multi-workspace users; a membership table is future work.

## ADR-006: Exact vector search first; HNSW only after measuring
- **Why:** exact cosine search with a tenant predicate has perfect recall at this size (~10–20k
  chunks). HNSW combined with a filter can return fewer than top-k results.
- **Cost:** linear scan latency, which will be measured (P50/P95) before deciding.

## ADR-007: FTS with `english` config + `websearch_to_tsquery`, plus a `simple`-config match for identifiers
- **Why:** English stemming helps prose but can break exact identifiers (CLI flags, error codes,
  API names). The `simple` configuration matches them verbatim.
- **Cost:** two tsvector columns/indexes. Ranking uses `ts_rank_cd`; this is not BM25.

## ADR-008: Object storage interface, LocalFS in dev and S3 in prod
- **Why:** no AWS account is needed until M8; the S3 implementation is tested with moto, and the
  calling code is identical in both environments.
- **Cost:** a small interface layer to maintain.

## ADR-009: Generation with the Google Gemini API (supersedes Bedrock ChatBedrockConverse / Nova)
- **Decision:** use a Gemini API key for generation instead of Amazon Bedrock.
- **How:** `ChatGoogleGenerativeAI` from `langchain-google-genai`, behind a small adapter;
  structured output `{answer, citations: [chunk_id], abstained}`; model name, temperature and
  token limits in config (a low-cost Flash-tier model, chosen and verified at M4). Key only from
  the `GOOGLE_API_KEY` env var. A fake chat model in all routine tests.
- **Consequences:** Bedrock is not used anywhere. AWS is needed only for hosting (EC2, EBS, S3,
  IAM, Budgets), so the IAM role needs no Bedrock permissions and the Mumbai Bedrock availability
  check is gone. The demo and README disclose that generation uses Gemini, not Bedrock.
- **Risks:** free-tier rate limits (benchmarks need throttling and retry/backoff); on the free tier
  Google may use prompts and responses to improve its products. That is acceptable here only
  because the corpus is public data; no private data is ever sent. Only the caller's own-tenant
  chunks are sent. Model names and pricing change, so they are verified at M4 rather than assumed.

## ADR-010: uv + Python 3.12 in Docker; images built for ARM64
- **Why:** Python 3.14 (installed locally) is too new for some wheels (onnxruntime, PyMuPDF). uv
  pins both the interpreter and the lockfile. The t4g target is ARM64, so images must be built
  multi-arch (buildx) or on the host.
- **Cost:** cross-arch builds are slower; arm64 wheel availability is checked during M1.

## ADR-011: Host on the AWS Free plan only (supersedes the t4g.medium sizing in MVP_PLAN §6)
- **Decision:** everything stays on the AWS **Free plan** ($100 signup credit). The account
  is never upgraded to Paid for this project.
- **Free plan limits (official AWS pages, read 17 Dec 2026):** usage is deducted from the credit;
  the plan ends after **6 months or when the credit runs out**, whichever comes first, and the
  account is then suspended. The demo video is the long-term fallback. Free-plan EC2 types include
  t3.small and t4g.small (not t4g.medium). Joining AWS Organizations, Control Tower or Partner
  Network upgrades the account to Paid.
- **Choice:** t4g.small (changed to t3.small by ADR-024), CPU credits **standard**, 16 GB gp3,
  one Elastic IP, private S3 bucket, Budgets, region **ap-south-1** (Mumbai).
- **Consequences:**
  - **2 GiB RAM** for Postgres + api + worker + Caddy: Postgres tuned small, uvicorn single
    process, the worker loads the bge model lazily, 2 GB swap file.
  - Nothing is built or indexed on the instance: the image is built locally and copied with
    `docker save | ssh docker load` (no ECR), the corpus is restored with `pg_dump`/`pg_restore`,
    the frontend is built locally.
  - No Route 53 or paid domain: a free DuckDNS name, with Caddy + Let's Encrypt for HTTPS.
  - No CloudWatch Logs agent; basic EC2 metrics + `docker logs`.
  - The budget tracks usage **before credits** (otherwise alerts never fire).
- **Fallback if 2 GiB proves too small:** run the worker inside the api process (one model copy)
  before considering a larger instance.

## ADR-012: Official BAAI bge-small ONNX weights at a pinned revision (refines ADR-002)
- **Finding (M2):** fastembed's built-in `BAAI/bge-small-en-v1.5` actually downloads
  `Qdrant/bge-small-en-v1.5-onnx-Q`, a third-party optimized/quantized conversion.
- **Decision:** use the official `BAAI/bge-small-en-v1.5` repository's `onnx/model.onnx` at
  revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (MIT), registered in fastembed as a custom
  model (CLS pooling, L2 normalization) and loaded from local files only. The tokenizer used for
  chunk sizing comes from the same revision.
- **Why:** the benchmark and résumé name "bge-small-en-v1.5"; that must be the real model.
  Pinning makes embeddings reproducible.
- **Cost:** 133 MB instead of 67 MB, baked into the Docker image.
- **Limitation found:** WordPiece turns any run of more than 100 characters without whitespace
  into one `[UNK]` token. Such strings (long URLs, base64) are invisible to semantic search;
  keyword search still indexes them. Token counts stay exact, so nothing is ever truncated.

## ADR-013: Job queue fencing, permanent vs transient failures, worker as a system actor
- **Fencing:** `attempts` is the fencing token. The write transaction first locks the job row and
  checks `state='running' AND attempts=<claimed attempt>`; a worker whose lease expired and whose
  job was reclaimed raises `LeaseLostError` and writes nothing.
- **Failures:** parse/indexing errors (bad PDF, no text) fail the job immediately; anything else
  (model, I/O, database) is retried until `max_attempts`, then failed. Retries are immediate (no
  backoff) at this scale.
- **Ordering:** FIFO by `created_at`, which is the enqueuing *transaction's* start time; jobs
  enqueued in one transaction are claimed in arbitrary order among themselves.
- **System actor:** the worker has no user. Its queries take `organization_id` from the job row,
  which the database guarantees matches the document (composite FK), never from user input.
- **Status semantics:** while a changed document is re-indexed, its old chunks stay searchable;
  if the re-index finally fails, the document shows `failed` although its previous version is
  still searchable. Revisit in M5/M7 if confusing.

## ADR-014: Container user uid 1000 and a shared data/storage bind mount (dev)
- **Why:** api (writes uploads), worker (reads them) and host-side dataset imports must share the
  local storage folder. A bind mount owned by the host user requires the container user to have
  the same uid; 1000 is the usual first Linux user and Ubuntu's default user on EC2. Build arg
  `APP_UID` overrides it.
- **Production:** S3 replaces the shared folder (ADR-008), so the uid no longer matters there.

## ADR-015: Retrieval details decided in M3
- **Keyword query handling:** both FTS columns are queried; score = `ts_rank_cd(english) +
  ts_rank_cd(simple)`, so a chunk matching both ways ranks higher. Leading dashes are removed
  before `websearch_to_tsquery`, because it reads `-word` as NOT (`-verbose` → `!'verbose'`); CLI
  flags are far more common than exclusions in a docs search. Quoted phrases and `or` still work.
- **Hybrid = RRF over the top 20 of each method**, k = 60, top 5 by default; ties by chunk ID.
  `fsum` makes scores independent of summation order. Candidates and k are settings for M6.
- **Query length:** semantic/hybrid queries are counted with the bge tokenizer (prefix included)
  and rejected over 510 tokens (422), because fastembed would truncate silently (ADR-003 rule).
- **What is searchable = what has chunks.** No filter on document status: chunks exist only after
  a successful index run and are swapped atomically (ADR-013).
- **Request body:** `extra="forbid"`, so an `organization_id` field is rejected, not ignored.
- **Known cost:** FTS ANDs all terms, so long questions often get no keyword hits; measured in M6.

## ADR-016: The api process holds its own query-embedding model
- **Why:** semantic search needs `embed_query` at request time. Calling the worker for each query
  would add a queue round trip and a new IPC path for no gain at this scale.
- **How:** one `BgeEmbeddings` per api process, loaded lazily on the first semantic query, so
  keyword-only use never loads it.
- **Measured (this laptop, Compose):** api 120.7 MiB at start → 314.4 MiB after the first semantic
  query (~+194 MiB); first query embed 761 ms (model load), then ~16–22 ms per query.
- **Cost on the 2 GiB server:** api ~315 MiB + worker up to ~530 MB while indexing + Postgres +
  Caddy. Indexing happens locally before deployment (ADR-011), so in production the worker is
  mostly idle. If memory is still too tight, ADR-011's fallback (worker inside the api process,
  one model copy) applies. To be measured on the instance in M8.

## ADR-017: Gemini model and generation settings (completes ADR-009)
- **Model:** `gemini-3.5-flash-lite`, verified 18 Dec 2026 on Google's pricing, models and
  deprecations pages: stable, no shutdown date announced, free tier available, paid
  $0.30 / $2.50 per 1M input / output tokens (output includes thinking tokens).
- **Rejected:** `gemini-3.1-flash-lite` (cheaper, but shuts down 7 May 2027, inside the demo
  window); `gemini-2.5-flash-lite` (cheapest, but access is limited to earlier users and its
  status was contradictory across Google's pages).
- **Settings (all in config, overridable by env):** temperature 0; `thinking_level="minimal"`
  (this model rejects `thinking_budget=0` per the library source); max 1,024 output tokens; 30 s
  timeout; 2 retries; `response_mime_type="application/json"` with the answer JSON schema.
- **Key handling:** `GOOGLE_API_KEY` only from env/.env as a `SecretStr`; not in reprs (tested).
  Without a key, `POST /search` returns 503 and the rest of the app works.
- **Smoke test (approved, 18 Dec 2026):** the API accepted these settings; one call used 240
  input + 38 output tokens. **Finding:** this model ignores `temperature` (fixed sampling
  defaults), so answers can vary between runs; the setting is kept for models that honour it.
  Gemini latency on real questions: not measured yet.

## ADR-018: Evidence policy before generation (owned and reviewed by hand)
- **Rule:** no context → abstain; any context chunk found by keyword (FTS matched every query
  term) → generate; else best cosine similarity ≥ `evidence_min_similarity` → generate; else
  abstain. Abstaining here never calls the model.
- **Threshold 0.65**, calibrated with `scripts/calibrate_evidence.py` on the 45 IBM train
  questions vs 20 synthetic off-topic questions: zero errors from 0.60 to 0.72, 0.65 chosen as
  the middle. Test questions are never used.
- **Why a keyword match counts as evidence regardless of similarity:** an FTS match needs every
  query term in one chunk, a stronger signal than a moderate similarity. 0 of 20 off-topic
  questions had one.
- **Limits:** small sample, a corpus built around the train gold documents, an easy off-topic
  set. Recalibrate on the full corpus in M6 (and check Wix separately). It is a pre-filter, not a
  relevance judge: in-domain unanswerable questions pass it, and the model must abstain on them.

## ADR-019: Answer format, citation validation and failure handling (validation owned by hand)
- **Short labels:** the model sees chunks as `S1..Sn` (by context rank), not UUIDs: fewer tokens
  and far less chance of a mangled ID. Labels map back to chunk IDs for this request only.
- **Own parsing:** we ask Gemini for JSON with a schema but parse and validate it ourselves with
  Pydantic (`{answer, citations, abstained}`), instead of `with_structured_output`. That gives
  the same code path with the fake model in tests and with Gemini in production.
- **Validation:** unparseable output, the model's own abstention, no citations, or any label
  (in the list or inline `[Sx]`) that wasn't supplied → abstain with a reason. A partially
  valid answer is never shown.
- **Prompt injection:** a fixed system message; every document text, title, section and the
  question HTML-escaped inside `<source>` blocks, so text can't close or forge a block.
- **Provider errors** (timeout, rate limit, outage) → abstention with reason `generation_error`;
  the exception type is logged, never the key.
- **Graph shape:** LangGraph `StateGraph` with separate `keyword_hits` / `semantic_hits` fields,
  parallel branches for hybrid with a fan-in, one DB session per branch, compiled once per
  process, no checkpointer (no state survives a request).

## ADR-020: Quotas in Postgres, request size limits, statement timeout (M5)
- **Decision:** fixed-window counters in a `usage_counters` table (migration 0002), not
  in process memory and not Redis (out of scope). One atomic `INSERT ... ON CONFLICT DO UPDATE
  ... RETURNING count` per check; tested exact under 8 parallel threads.
- **Limits ("demo-safe"):** `/search` 30 per user per day and 300 global per day (the
  global one caps Gemini usage); `/retrieve` 30 per user per minute. All configurable. 429 with
  `Retry-After`. The per-user check runs first, so a user over their own limit never spends the
  global quota. Denied requests are counted too.
- **Order:** authentication, then quota, then any work: anonymous requests consume nothing, and a
  denied search never reaches the model (tested).
- **Known edges:** windows are aligned to UTC, so a burst across a window boundary can briefly
  reach 2x the limit. Requests with an invalid body still count (FastAPI runs dependencies
  before reporting body errors).
- **Request size:** uploads keep 10 MB; every other request is limited to 64 KB by
  `Content-Length`, rejected before the body is read (413).
- **Timeouts:** Postgres `statement_timeout` 30 s on every connection; Gemini 30 s with 2
  retries (ADR-017). Request timeouts at the proxy come with Caddy (M8).

## ADR-021: Document access, signed source links, delete (M5)
- **404 for other tenants' IDs** on every ID route (details, source link, download, delete,
  jobs). For admin-only routes the role check runs first, so a member gets the same 403 for
  their own, another tenant's and a random ID. The answer doesn't depend on the ID, so nothing
  leaks (tested); this is how CLAUDE.md's "404, not 403" rule is applied to role failures.
- **Source links:** `GET /documents/{id}/source` returns `{url, expires_in}` after the
  normal token check. S3: a presigned GET (5 min). Local disk: an API download link with an
  HMAC-SHA256 over user, organization, document and expiry, keyed by a purpose-derived key from
  the JWT secret. The download re-checks that the user still belongs to the organization and
  looks the document up scoped to that organization. Any failure is 404.
- **Serving originals safely:** `X-Content-Type-Options: nosniff`, `Content-Security-Policy:
  sandbox`, `Cache-Control: private, no-store`, `Referrer-Policy: no-referrer`; HTML is always
  `attachment`, so an uploaded page never runs on the app's origin.
- **Delete (admin):** delete the row (chunks and jobs cascade), commit, then delete every stored
  version under the document's prefix. A failed file removal is logged and doesn't undo the
  delete (orphans are private). A worker indexing the document at that moment loses its job row,
  so its fenced write fails and it writes nothing (tested).

## ADR-022: Benchmark protocol (M6)
- **Corpus:** all 1,144 IBM documents; Wix = gold articles of 50 seeded expert questions
  + seeded distractors = 500 articles. Pinned dataset revisions; seed 13.
- **Splits:** IBM's own `train` (45, tuning) / `test` (30, final). WixQA has no split, so 50
  expert questions were fixed once in `evaluation/manifests/wix_questions.json`: 20 `dev`
  (tuning) / 30 `test` (final), each with its question's SHA-256 (checked on load).
- **Scoring:** chunks collapsed to documents (each at its best chunk's rank) before Recall@5/@10,
  MRR@10, nDCG@10 with binary relevance. Depth: every candidate (20 per method, up to 40 fused).
  The run stops unless every gold document is indexed (coverage check).
- **Uncertainty:** seeded percentile bootstrap (2,000 resamples) 95% intervals; with 30
  questions they are wide and are always reported next to the means. A constant score gives a
  zero-width interval, which is not certainty.
- **Latency:** the service's measured total per query (query embedding included), single
  process, sequential, after one untimed warm-up per method; nearest-rank P50/P95.
- **Reproduction:** `python -m evaluation.reproduce` drops and recreates a separate
  `atlas_bench` database and `data/bench_storage`, never the dev data.
- **Finding:** keyword search (FTS, all terms required) returns nothing for 27/30 Wix test
  questions (long, conversational) and 7/30 IBM test questions, so Wix hybrid ≈ semantic. Changing
  keyword semantics (e.g. OR of terms) would be a new decision, measured on tuning splits only.
- **Evidence threshold re-checked on the full corpus (tuning questions only):** from 0.62 to
  0.66, no tuning question is wrongly abstained in either workspace, and every off-topic question
  without a keyword match abstains; 0.65 kept (ADR-018), close to Wix's upper edge (first wrong
  abstention at 0.67). Two "off-topic" questions (planets, tomatoes) keyword-match the large IBM
  corpus and pass the pre-check at any threshold; for those the model must abstain.

## ADR-023: Frontend shape, one origin, session storage, numbers only from the API (M7)
- **Decision:** React 19 + Vite + TypeScript + Tailwind v4, no router, state manager, UI
  kit or chart library; four screens switched with plain state. Tests: Vitest + Testing Library
  in jsdom; lint: ESLint + typescript-eslint + react-hooks. Exact versions in
  `frontend/package-lock.json`. Helper dev packages beyond the approved list: `@eslint/js`,
  `globals`, `@testing-library/jest-dom`, `@types/react`, `@types/react-dom` (config/typing only).
- **One origin:** the browser only calls `/api/*`. Vite (dev) and Caddy (Compose, later M8)
  strip the prefix and forward to FastAPI, so the backend needs no CORS configuration. Local
  signed source links (API paths) get the same prefix in the browser.
- **Caddy now:** `caddy:2.10.2-alpine` (multi-arch) serves `frontend/dist` read-only on
  `127.0.0.1:8080`, plain HTTP. Static responses get a strict CSP (`default-src 'self'`, no
  inline script, `frame-ancestors 'none'`), `nosniff`, `no-referrer`, `X-Frame-Options: DENY`.
  API responses keep the backend's own headers. HTTPS and the domain come in M8.
- **Token:** `sessionStorage` (survives a refresh, not closing the tab), never
  `localStorage`; a 401 clears it and returns to the login screen. Trade-off: script injected
  into the page could read it; mitigated by the short JWT expiry and the CSP. Memory-only was the
  safer alternative but logs the user out on every refresh.
- **Two read-only endpoints:** `GET /workspace` (name, role, document counts by status,
  chunks, dataset snapshot = dataset/revision/license and first/last `imported_at` aggregated from
  `source_metadata`, upload limits) and `GET /benchmark` (the newest `benchmark-test-*` folder
  under `benchmark_results_root`, the caller's dataset only via `benchmark_datasets` slug map;
  missing or malformed files mean `available: false`, never defaults). Both are tenant-scoped and
  in the route access matrix. Compose mounts `evaluation/results` read-only into `api`. Rejected:
  bundling `summary.json` into the build (ships every workspace's numbers to every user, needs a
  rebuild when results change).
- **No hard-coded numbers:** every count, metric and timing on screen comes from a response;
  unmeasured values render "not measured". A test scans the UI source for measurement-like
  literals (decimals, numbers with units); page tests check that the numbers shown are exactly the
  mocked ones.
- **Untrusted text:** passages, titles and answers are rendered as React text, never as HTML;
  only `[S<n>]` markers whose label the backend validated become buttons.

## ADR-024: x86 t3.small instead of ARM t4g.small (amends ADR-011, M8)
- **Decision (20 Dec 2026):** the server is an **EC2 t3.small** (x86_64, 2 vCPU, 2 GiB,
  Free-plan eligible). Everything else in ADR-011 stands.
- **Why:** the laptop is x86_64, so the image it builds runs on the server as is. ARM would need
  emulated builds on the laptop or building on the server.
- **Cost:** ≈ $21.5/month of credit in Mumbai (third-party price lists, not a verified quote), so
  the $100 lasts ≈ 4.6 months. The real rate is read from Billing in M8.4.
- The Dockerfile still supports arm64; only the shipped image is x86_64.

## ADR-025: Public demo access without a password, limited per IP (extends ADR-020, M8)
- **Decision (23 Dec 2026):** `POST /auth/demo {workspace}` signs a visitor in as the read-only
  member of a demo workspace. Off by default (`DEMO_LOGIN_ENABLED`); on in
  `infra/compose.prod.yaml`.
- **Why:** the live demo asked for a password nobody had. Removing login would remove the tenant
  isolation the project shows. Publishing the member password would let one visitor use up the
  shared account's daily searches for everyone.
- **Tenant rule still holds:** the request picks from a configured list of public workspaces, as
  an email does in a normal login. After that the tenant comes only from the token and the user's
  row. The role is always member. Disabled, private and unknown workspaces all answer the same 404.
- **Limits:** with demo access on, every member's quota is counted per IP: `/search` 10 a day
  across both workspaces, `/retrieve` 30 a minute. Admins keep per-user quotas; the global 300
  searches a day still caps Gemini. Both login routes: 10 per IP per minute (before this, password
  login had no limit).
- **Client IP:** Caddy overwrites `X-Forwarded-For` and the api port is not published, so uvicorn
  may trust the header (`FORWARDED_ALLOW_IPS=*`, production compose file only). IPv6 callers are
  counted per /64.
- **Trade-offs:** people behind one office or campus address share a limit; someone with many
  addresses can use up the day's 300 searches. IP addresses are stored in `usage_counters` until
  the cleanup after two days.
