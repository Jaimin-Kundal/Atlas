# Atlas implementation plan (milestones)

Reference spec: `docs/MVP_PLAN.md`. Decisions: `docs/DECISIONS.md` (they override the spec where they
differ). Working rules: `CLAUDE.md`.

**Current status:** M1 implemented on branch `m1-foundation` (17 Dec 2026), all acceptance criteria
verified; awaiting your sign-off. M2 needs explicit approval.

## Agreed changes from the reference plan
- Embeddings: **bge-small-en-v1.5 (384-d), local CPU**, everywhere including the demo (ADR-002).
- Generation: **Google Gemini API** via `langchain-google-genai` (ADR-009). **No Bedrock.**
- AWS is used **only for hosting** (EC2, EBS, S3, IAM, Budgets), and only in M8 with approval.
- AWS stays on the **Free plan** with the $100 credit: **t4g.small** (2 GiB), not t4g.medium
  (ADR-011). The account is never upgraded to Paid for this project.

## How every milestone runs
branch (`mN-name`) → written proposal → **your approval** → implementation → acceptance criteria
shown passing with real command output → **your sign-off** → next milestone.

Mapping to the reference four-day schedule: M1–M3 ≈ Day 1, M4–M5 ≈ Day 2, M6–M7 ≈ Day 3, M8 ≈ Day 4.

## Architecture

```
Browser ─HTTPS─> Caddy ─┬─> static React build
                        └─> FastAPI (api) ──> Postgres+pgvector (orgs, users, documents, chunks, jobs)
                                 │  ├─ retrieval module (FTS | vector | RRF)  ← also called by benchmark
                                 │  ├─ LangGraph query graph → chat adapter (Gemini API / fake in tests)
                                 │  └─ upload → object storage (S3 in prod / local FS in dev) + job row
                        worker ──> claims job (FOR UPDATE SKIP LOCKED) → parse → split → bge embed → chunks
```

Embedding runs in-process on CPU (api for queries, worker for passages). Only Caddy's 80/443 are
public. The only outbound model traffic is api → Gemini API.

---

## M1: Foundation (repo, stack, schema, auth). Needs your approval to start

**Scope**
- `git init`, the repo skeleton from MVP_PLAN §8, `.gitignore`, `.env.example`, `LICENSES.md` stub.
- `backend/` uv project, Python 3.12, pinned `uv.lock`; ruff, mypy, pytest configured.
- `infra/compose.yaml`: `db` (pgvector/pgvector:pg17, named volume) + `api`.
- Alembic migration: `organizations`, `users`, `documents`, `chunks` (`vector(384)`, generated
  tsvector columns for `english` and `simple`, GIN indexes), `ingestion_jobs`. Composite FK
  `chunks(organization_id, document_id) → documents(organization_id, id)`; unique
  `documents(organization_id, source_id)`.
- Argon2id password hashing, HS256 JWT with expiry, `TenantContext` dependency built from the
  token + DB user.
- Endpoints: `GET /health`, `POST /auth/login`, `GET /documents` (tenant-scoped; empty for now).
- `scripts/seed_demo.py`: orgs `ibm-demo`, `wix-demo`; one admin + one read-only member each.

**Key files:** `backend/main.py`, `backend/config.py`, `backend/database/{models.py,session.py}`,
`backend/database/migrations/`, `backend/auth/{security.py,deps.py}`,
`backend/api/{auth.py,documents.py,health.py}`, `infra/compose.yaml`, `tests/conftest.py`,
`tests/test_auth.py`, `tests/test_isolation.py`.

**Depends on:** Docker and uv locally. No AWS, no Gemini, no model download.

**Acceptance criteria**
1. `docker compose up` brings up db + api; `/health` reports DB connectivity and the pgvector version.
2. `alembic upgrade head` then `alembic downgrade base` both succeed on a fresh DB.
3. Seeded users can log in and get a JWT; a wrong password, expired token or forged token → 401.
4. Tenant A's `GET /documents` never returns tenant B's canary rows (test).
5. A DB test shows the composite FK rejects a chunk whose org differs from its document's org.
6. ruff, mypy and pytest pass; output included in the report.

**Challenges:** Alembic autogenerate misses composite FKs and generated tsvector columns, so that
part of the migration is hand-written. Test DB fixtures must be fast but isolated
(transaction-per-test rollback). Checking arm64 wheels for all pinned dependencies early.

---

## M2: Ingestion pipeline (datasets → chunks)

**Scope**
- `scripts/inspect_datasets.py`: prints the real splits and features of watsonxDocsQA and WixQA,
  saves them to `evaluation/manifests/`. Runs before the importer is written.
- `scripts/import_datasets.py`: IBM 50-doc smoke set; keeps source ID, URL, title, tenant, dataset
  revision, content hash, snapshot date. QA labels are stored **outside** the searchable corpus.
- LangChain `Embeddings` subclass for bge-small via fastembed (model baked into the image).
- Token-aware `RecursiveCharacterTextSplitter` using the bge tokenizer (ADR-003).
- `backend/workers/ingest.py`: lease-based claiming (`FOR UPDATE SKIP LOCKED`), bounded retries,
  expired-lease recovery, content-hash dedup, atomic chunk replacement.
- `POST /documents` (admin only; PDF/TXT/MD/HTML; size limit) → storage + job row;
  `GET /jobs/{id}`; PyMuPDF parsing that keeps page numbers.
- Storage interface: LocalFS (dev) and S3 (tested with moto) (ADR-008).

**Depends on:** M1. Free Hugging Face downloads (datasets + model weights).

**Acceptance criteria**
1. The 50 IBM docs are indexed; 0 chunks over 510 tokens.
2. Re-running the import creates no duplicate documents or chunks.
3. A worker killed mid-job: the lease expires and another claim finishes the job.
4. An embedder that always fails → job ends `failed` with an error after N attempts.
5. An uploaded PDF's chunks keep page numbers.
6. Non-admin upload → 403; oversized → 413; unsupported type → 415.
7. Embedding throughput measured and reported (docs/min on this machine).

**Challenges:** real dataset schemas may differ from the cards; CPU embedding speed (batching);
cleaning HTML/markdown in the IBM pages.

---

## M3: Retrieval (keyword, semantic, hybrid) + `POST /retrieve`

**Scope:** `backend/retrieval/{keyword.py,semantic.py,rrf.py,service.py}`.
- Keyword: FTS top 20, tenant predicate, `ts_rank_cd` (ADR-007).
- Semantic: query embedding + pgvector cosine `<=>`, tenant predicate, exact search, top 20 (ADR-006).
- Hybrid: RRF `Σ 1/(60 + rank)`, missing lists contribute 0, dedup, stable tie-break on chunk ID, top 5.
- `POST /retrieve` (no LLM): source IDs, excerpts, page/section, rank, per-stage timings.
- **User-owned:** `rrf.py` and the tenant SQL. We review them line by line together.

**Acceptance criteria**
1. RRF unit tests: missing entries contribute 0, deterministic ties, dedup, hand-computed scores.
2. An exact-identifier query is found by keyword; a paraphrased query is found by semantic.
3. Every mode is tenant-filtered (canary test per mode).
4. Timings in responses are measured, not constant.

**Challenges:** the stemmer vs identifiers; score scales that can't be compared across methods
(which is why fusion is rank-based); query embedding latency on CPU.

---

## M4: LangGraph query graph, citations, abstention, `POST /search`

**Scope:** `backend/rag/{state.py,graph.py,nodes.py,citations.py}` + the Gemini chat adapter.
- Typed state with separate `keyword_hits` / `semantic_hits`; method router; parallel branches with
  a fan-in for hybrid; evidence-check conditional edge → abstain | generate → validate citation IDs → END.
- Compiled once, invoked per request; immutable tenant context; separate DB sessions per branch.
- Structured output `{answer, citations: [chunk_id], abstained}`; invalid citation IDs → safe
  abstention. The prompt marks sources as untrusted data. Context and output token limits.

**Depends on:** M3. **Gates:** (a) you put your Gemini key in your local `.env` yourself (never
pasted into chat or committed); (b) the first real Gemini call needs your approval. Everything is
built and tested with a fake chat model first.

**Acceptance criteria**
1. Graph tests for each route (keyword / semantic / hybrid / abstain).
2. A made-up citation ID in model output is rejected.
3. Empty or low-evidence retrieval abstains **without** calling the LLM.
4. Injected instructions inside a document don't change the prompt structure (fake-model test).
5. One opt-in real Gemini smoke test (`pytest -m cloud`), run only after approval.

**Challenges:** tuning the evidence threshold on IBM **train** questions only; free-tier rate
limits; structured-output reliability (fall back to abstention on parse failure); confirming the
current Flash-tier model name and price at this point instead of assuming them.

---

## M5: Security and reliability verification

**Scope:** complete `tests/test_isolation.py` and the reliability tests.
- Per tenant, canary docs against: list, get, source, job, delete, search (3 modes), retrieve,
  signed URL, with guessed IDs. Prompt-injection documents.
- Oversized/unsupported files; expired/forged JWT; read-only members can't mutate.
- Duplicate ingestion, failed embedding, lease recovery, persistence across `docker compose restart`.
- Per-user and global query quotas (also protects the Gemini quota), request size limits, timeouts.

**Acceptance criteria**
1. Zero leakage across all paths; the test matrix is included in the report.
2. A test enumerates all FastAPI routes and fails if any route has no authorization test.
3. Data survives a restart.

**Challenges:** making sure no endpoint is missed (hence the route-enumeration test).

---

## M6: Full corpus and benchmark

**Scope**
- Index all 1,144 IBM docs and a seeded Wix subset (300–1,000 articles + 50 QA, fixed dev/test IDs,
  all gold docs + seeded distractors, manifest recorded).
- `evaluation/benchmark.py`: Recall@5/@10, MRR, nDCG@10 at document level (chunks deduplicated to
  doc IDs), P50/P95 retrieval latency (including query embedding).
- Exports to `evaluation/results/`: per-query JSON/CSV, aggregates, config, corpus manifest,
  machine/timing conditions.
- Small answer-quality subset vs an LLM-only Gemini baseline (same model and settings); needs
  approval for the Gemini calls; throttled for free-tier limits.
- **User-owned:** the metric implementations.

**Acceptance criteria**
1. Metric unit tests against hand-computed examples.
2. Gold-document coverage check passes before scoring.
3. Final IBM numbers use only the 30 test questions; nothing is tuned on them.
4. Results reproduce from a clean DB with one command.

**Challenges:** 30 IBM test questions means wide uncertainty, so this is reported honestly as a
subset benchmark; CPU time for indexing ~2k docs (measured).

---

## M7: Frontend

**Status:** implemented on branch `m7-frontend` (20 Dec 2026); evidence in
`docs/milestones/M7_frontend.md`. Awaiting the end-to-end demo run and your sign-off.

**Scope:** React + Vite + TS + Tailwind.
- Login + workspace indicator; Search (answer, citations, passages, loading/error/abstention);
  Documents (metadata, job status, admin-only upload/delete); Retrieval playground (three ranked
  lists, real timings, benchmark summary loaded from results; no LLM call by default).
- Corpus snapshot dates and a "simulated workspaces" disclaimer; note that answers come from Gemini.
- Accessible, responsive, simple.

**Acceptance criteria**
1. `npm run build`, `npm run lint`, `npm test` pass.
2. The two-minute demo script works end to end locally against the real backend.
3. No hard-coded or fake numbers anywhere in the UI.

---

## M8: AWS release on the Free plan. Every step needs explicit approval

Target (ADR-011): ap-south-1, **t4g.small** (ARM64, 2 vCPU, 2 GiB), CPU credits **standard**,
16 GB gp3, one Elastic IP, private S3, Budgets. Estimated credit burn ≈ $17–18/month (not a
verified quote); the Free plan ends 6 months after account creation at the latest.

- **M8.0 Account readiness (read-only, done by you, can happen any time):** in the console check
  Billing and Cost Management → **Free Tier** (confirm "Free plan" and days remaining) and →
  **Credits** (balance and expiry). Note the account creation date: the demo can stay up only until
  6 months after it. Optional: the console's "Explore AWS" activities can add up to $100 more
  credit; only do the ones that don't leave resources running.
- **M8.1 (approval):** AWS Budgets first: a monthly cost budget that **excludes credits** (so it
  tracks real burn), alerts at $5 / $15 / $25, plus Free Tier usage email alerts. Then a private S3
  bucket (Block Public Access, tenant-prefixed keys) and a least-privilege IAM instance role
  (that bucket only). MFA on the root user; daily work through an IAM user/role, not root.
- **M8.2 (approval + pricing calculator check for Mumbai):** EC2 t4g.small, Ubuntu arm64,
  **credit specification = standard**, 16 GB encrypted gp3, Elastic IP; security group 80/443
  public, 22 from your IP only. 2 GB swap file.
- **M8.3:** arm64 images built locally (buildx) and copied with `docker save | ssh docker load`;
  frontend built locally; corpus restored with `pg_dump`/`pg_restore` (no embedding or building on
  the instance). Secrets in a host `.env` (mode 600, outside the repo, includes `GOOGLE_API_KEY`).
  Free DNS name (e.g. DuckDNS) → Elastic IP, Caddy + Let's Encrypt HTTPS. Postgres tuned for
  2 GiB; worker loads the model lazily. Migrations, seeded read-only accounts.
- **M8.4:** live smoke tests (/health, real QA, all isolation paths, restart persistence), memory
  headroom measured under a short load test, DB backup downloaded to your machine + restore test,
  README, ARCHITECTURE.md, demo video, résumé bullets from measured numbers.
- **Teardown plan (documented, run when you decide):** terminate the instance, release the Elastic
  IP, delete the EBS volume and S3 bucket. A stopped instance still burns credits for EBS + IP.

**Acceptance criteria:** HTTPS demo reachable; all isolation tests pass against the live URL;
data survives a reboot; Billing shows the account still on the Free plan and the credit burn
matches the estimate within reason after the first week.

**Challenges:** 2 GiB RAM is tight (mitigations in ADR-011; fallback: worker inside the api
process); the hard 6-month end of the Free plan; ap-south-1 availability of t4g.small and its exact
price; the free DNS provider is a third party; credits deplete even while the instance is stopped
(EBS + IPv4).

---

## Cross-cutting risks
- **Schedule:** 24–32 h stretch. Fallback order: smaller labeled subsets, a CLI-only benchmark,
  defer GitLab/RAGAS/LangSmith/styling. Never cut authorization, tests, HTTPS or honest measurement.
- **LLM dependency:** only M4 (smoke test), M6 (answer quality) and the live demo call Gemini; the
  rest is LLM-free. Rate limits are handled by quotas, throttling and backoff.
- **Dependency drift:** LangChain, LangGraph and langchain-google-genai move fast. Exact versions
  are pinned in uv.lock and checked against current docs at M1 and M4.

## Future (not built in v0.1)
GitLab handbook tenant; RAGAS; LangSmith; database RLS; HNSW tuning; reranking and query rewriting;
connectors and document-level ACLs; caching and parallel workers; managed DB and horizontal scaling;
re-hosting the demo (e.g. Oracle Cloud Always Free) before the AWS Free plan ends (ADR-011).
