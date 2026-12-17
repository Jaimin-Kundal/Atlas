# Atlas — Enterprise RAG MVP

Implementation specification · v0.2 · 16 December 2026

> **Source:** Markdown conversion of `docs/Atlas_Refined_MVP_Plan.docx`, kept as the reference plan.
>
> **Deviations agreed since v0.2** (details in `docs/DECISIONS.md`; where they conflict with the text below, the deviations win):
> - **Embeddings:** `BAAI/bge-small-en-v1.5` (384 dimensions, local CPU inference) replaces Bedrock Titan Text Embeddings V2 (512 dimensions) for the whole project, including the live demo (ADR-002). `chunks.vector(512)` becomes `vector(384)`.
> - **Generation:** the Google Gemini API (via `langchain-google-genai`) replaces Bedrock `ChatBedrockConverse` / Nova (ADR-009). **Bedrock is not used at all**; AWS is used only for hosting (EC2, EBS, S3, IAM, Budgets).
> - **Hosting:** AWS **Free plan** only ($100 credit, ≤ 6 months): **t4g.small** (2 GiB) instead of t4g.medium, 16 GB gp3, free DNS name instead of a paid domain (ADR-011).
> - **Chunk size:** 350–450 bge tokens with a hard ceiling of 510, instead of 400–600, because bge truncates input at 512 tokens (ADR-003).
>
> The rest of this document is the original v0.2 text, unchanged. Mentions of Bedrock, Titan, Nova and `langchain-aws` are superseded by the deviations above.

Build a résumé-ready, AWS-hosted enterprise knowledge retrieval platform using LangChain, LangGraph and real public enterprise documentation. The release goal is a working live demo, reproducible benchmark and public repository, not a fully production-grade enterprise system.

## 1. Problem, solution and success criteria

Enterprise information is scattered across product documentation, support articles and company policies. Employees and support agents spend time locating relevant passages and reconciling information. Keyword-only retrieval may miss paraphrases; an ungrounded LLM may invent answers. A shared knowledge system also needs explicit access control.

Atlas provides natural-language answers over authorized knowledge bases, cites source passages and exposes a retrieval playground for comparing lexical, semantic and hybrid search. The initial users are support agents and engineering teams.

| Approach | What it offers / what Atlas adds |
|---|---|
| Traditional search | Documents and links; users must synthesize answers. |
| LLM without retrieval | Fluent answers, but no reliable grounding in the chosen corpus. |
| Basic vector RAG | Semantic search; may miss exact identifiers or lack tenant boundaries. |
| Atlas MVP | Hybrid retrieval, citation references, tenant isolation, reproducible evaluation and live cloud demo. |

Amazon Q Business and Onyx are useful reference products, not competitors Atlas claims to outperform. The differentiator for an internship portfolio is the visible engineering work and measured trade-offs.

### Release scope

- Two simulated workspaces using IBM and Wix public documentation; GitLab is optional after the MVP.
- Authenticated, tenant-scoped keyword, vector and hybrid search; cited answers and abstention when evidence is insufficient.
- S3-backed upload, asynchronous ingestion, job status and restricted document management.
- Three primary screens: search, documents, retrieval playground; a simple login and workspace indicator.
- Automated security and retrieval tests, benchmark export, AWS HTTPS deployment, README and two-minute video.

Schedule: four focused days is a stretch target (roughly 24–32 hours); release a smaller complete system if needed. Apply early rather than waiting for every feature. The internship closing date has not been verified.

## 2. Real-world data and demo

| Dataset | Published scale and provenance | MVP selection |
|---|---|---|
| IBM watsonxDocsQA [1] | 1,144 real product documentation pages; 75 labeled QA pairs. | Smoke-test with 50 docs; then index all 1,144. Use published 45 train / 30 test QA split. |
| WixQA [2] | 6,221 public help articles; 200 authentic support tickets with expert answers. | Select 300–1,000 articles and 50 QA pairs; full corpus later. |
| GitLab Handbook [3] | Real public company and engineering handbook; no ready-made gold QA set. | Optional employee-assistant extension, 50–200 pages. |

These are simulated tenants populated with public data, not official accounts or company partnerships. IBM documentation and Wix articles are snapshots, not guaranteed-current product guidance.

### Dataset loading

```python
from datasets import load_dataset
ibm = load_dataset("ibm-research/watsonxDocsQA", "corpus", split="train")
ibm_qa = load_dataset("ibm-research/watsonxDocsQA", "question_answers")
wix = load_dataset("Wix/WixQA", "wix_kb_corpus")
wix_qa = load_dataset("Wix/WixQA", "wixqa_expertwritten")
```

Inspect actual split names and feature schema before importing; do not assume QA is always in the train split. For IBM, use the actual gold-ID field from the loaded schema (the card metadata lists `correct_answer_document_ids`). Wix maps `article_ids` to corpus `id`. Normalize labels to a list of strings.

### Reproducible corpus construction

- Preserve source IDs, URL, title, tenant, dataset revision, content hash and source snapshot date. Keep reference answers and labels outside the searchable corpus.
- Fix Wix development/test question IDs (e.g. 15/35), retain all gold articles for selected questions and add seeded distractors. Record the subset manifest and report it as a subset benchmark, not full-corpus performance.
- Use IBM train questions for tuning and its 30 test questions for final evaluation. Ensure gold-document coverage before scoring. Add synthetic private canary documents only for security tests.
- IBM lists Apache 2.0; WixQA lists MIT. Include attribution and license notices; verify handbook redistribution terms if added. Never imply access to private corporate data.

### Demo queries

Select verified QA examples directly from the datasets: IBM model deployment / technical configuration; Wix custom domains / store configuration. Include an exact identifier, paraphrased query, multi-document question and unanswerable query. Show the same search under two different tenant logins and demonstrate denial of a cross-tenant document request.

## 3. Architecture and technology stack

Architecture: modular monolith plus separate ingestion worker on one EC2 instance. This is not a distributed or highly available deployment.

| Layer | Selected implementation |
|---|---|
| UI and API | React + Vite + TypeScript + Tailwind; FastAPI, Pydantic, SQLAlchemy, Alembic |
| RAG components | LangChain document abstractions, RecursiveCharacterTextSplitter, prompt templates, langchain-aws |
| RAG orchestration | LangGraph StateGraph, typed state, explicit nodes and conditional edges |
| Retrieval | PostgreSQL native FTS (GIN index), pgvector cosine distance, custom RRF |
| Models | BedrockEmbeddings with Titan Text Embeddings V2 (start at 512 dimensions); ChatBedrockConverse with an available low-cost Nova text model |
| Ingestion | PyMuPDF / text parsing, Hugging Face datasets, Python worker and PostgreSQL job table |
| Infrastructure | Docker Compose, EC2, EBS, private S3, IAM role, Caddy HTTPS |
| Quality | Pytest, reproducible Python evaluation; RAGAS optional for generation evaluation; LangSmith optional, with sensitive traces disabled |

### Service boundaries

- Browser → Caddy HTTPS → React and FastAPI. Only web ports are publicly exposed.
- FastAPI → PostgreSQL for identities, metadata, jobs and indexes; → Bedrock for query embeddings and generation.
- Upload API → private S3 + job row. Worker → S3 → parser → LangChain splitter → Bedrock embeddings → PostgreSQL chunks.
- Retrieval module is independent of the LLM and directly callable by evaluation and playground endpoints.

### Database schema

| Table | Key fields |
|---|---|
| organizations, users | Organization ID, user ID, password hash, role, membership |
| documents | ID, organization ID, source ID/URL, S3 key, content hash, status |
| chunks | ID, document ID, organization ID, text, page/section, vector(512), tsvector |
| ingestion_jobs | ID, document ID, state, attempts, lease expiry, error |

Add a composite tenant/document foreign key and unique tenant/source constraint. Keep embedding model/dimensions in configuration; a model change requires reindexing. Use separate DB sessions for concurrent retrieval nodes. Derive tenant identity from authentication, never arbitrary request fields.

### API contract

`POST /auth/login`; `GET /documents`; `POST /documents` (admin); `GET /jobs/{id}`; `POST /search` (query, method, top_k); `POST /retrieve` (no LLM); `GET /documents/{id}/source`; `DELETE /documents/{id}` (admin); `GET /health`. Return source IDs, excerpts, page/section, rank and measured timings; enforce authorization on every endpoint.

## 4. LangChain and LangGraph design

### Ingestion pipeline

Validate file type and size → store original in private S3 → enqueue job → parse text/PDF → LangChain split → embed → persist chunks → mark indexed. Start with 400–600 tokens per chunk and 50–100 overlap using a token-aware length function, preserving headings and source metadata. For text-only PDFs, preserve page numbers; scanned PDF OCR is out of scope.

Use PostgreSQL `FOR UPDATE SKIP LOCKED` to claim jobs with expiring leases. Add bounded retries, content-hash deduplication and atomic replacement of indexed chunks. Recover expired jobs; show failed status instead of silently dropping work.

### Query graph (one request, no autonomous agents)

```
START -> authenticated request context / method router
             | keyword       | semantic      | hybrid (both)
             v               v               v
           FTS         embed + pgvector     FTS || dense
             \               |              /
              -> select results / RRF merge
                         |
                  evidence check
                    /          \
              abstain         generate cited answer
                    |          |
                    |     validate citation IDs
                    +---------> END
```

Use StateGraph with distinct `keyword_hits` and `semantic_hits` state fields, a fan-in barrier for hybrid execution and a conditional edge for abstention. Build state from authenticated server context; pass immutable tenant context to nodes. Use separate sessions or connections for parallel branches. Compile once, invoke per request; do not share conversation state between tenants.

### Custom retrieval and ranking

- **Keyword:** parameterized PostgreSQL FTS query, tenant predicate, `ts_rank_cd` ordering and top 20 chunks. This is not BM25.
- **Semantic:** Bedrock query embedding, tenant predicate, cosine-distance order, top 20 chunks. Start with exact search; add HNSW only after measuring filtered recall and speed.
- **RRF:** score(chunk) = sum of 1 / (60 + rank) over lists containing the chunk; missing entries contribute zero. Deduplicate and sort with a stable tie-breaker; select top 5 as starting context.
- **Generation:** use ChatBedrockConverse and explicit prompt/context. Treat source text as untrusted content. Require structured citations referencing supplied chunk IDs; reject invalid references and return a safe abstention if needed. Citation existence does not establish factual support.

LangChain handles reusable integration components; LangGraph controls workflow. You own SQL, RRF, tenant checks, evidence policy, citation validation and benchmark logic. Do not use Bedrock Knowledge Bases or an opaque end-to-end RAG chain for the core MVP.

## 5. Evaluation, security and demo interface

### Benchmark protocol

Compare keyword, semantic and hybrid retrieval on identical corpus snapshots, tenant scope and top-K settings. Compare answer quality on a small fixed subset against an LLM-only baseline using the same model and generation settings. Deduplicate retrieved chunks into original document IDs before scoring document-level retrieval. Never tune on held-out questions.

| Metric | How to measure |
|---|---|
| Recall@5 / @10 | Gold document IDs retrieved / total gold IDs |
| MRR / nDCG@10 | First relevant rank; discounted ranking quality |
| Answer quality | Correct / partial / incorrect against reference answers |
| Citation support / abstention | Manually check evidence support and unanswerable queries |
| P50 / P95 latency | Retrieval including query embedding; report end-to-end separately |
| Cost and leakage | Model token/request cost estimate; unauthorized hits/downloads in tests |

Export per-query JSON/CSV, aggregate results, corpus manifest, model configuration and timing conditions. RAGAS can supplement manual answer review if time permits. Actual results may favor any retrieval method; do not fabricate metrics or claim production scale.

### Required security and reliability tests

- Tenant A cannot retrieve Tenant B canary, list its documents, access guessed source/job IDs, delete them or get a signed URL. Test each search mode and prompt injection attempts.
- Reject unauthorized requests, oversized/unsupported files and invalid citation IDs. Keep S3 private; sign source URLs only after authorization. Use Argon2 password hashing and expiring signed JWTs. Add database RLS later or if time permits.
- Test duplicate ingestion, failed embedding calls, retry/lease recovery and database persistence after restart. Mock Bedrock for routine CI tests; keep cloud smoke tests opt-in.

### Minimal frontend

| Screen | Required behavior |
|---|---|
| Login / workspace indicator | Seeded read-only demo accounts; clear active tenant |
| Search | Answers, source passages, citations, loading/error/abstention states |
| Documents | List source metadata and job status; admin-only upload/delete |
| Retrieval playground | Three ranked lists, actual timings and benchmark summary; no LLM call by default |

Avoid decorative analytics and fabricated sample values in the live product. Use a simple, responsive interface with consistent typography and accessible controls. Show corpus snapshot dates and a disclaimer that workspaces are independently assembled demos.

## 6. AWS deployment and budget

| Service | MVP configuration |
|---|---|
| EC2 | Start with t4g.medium (ARM64, 2 vCPU / 4 GiB); use t3.medium if dependency compatibility fails. Ubuntu + Docker Compose. |
| EBS | 20 GB encrypted gp3 initially; monitor actual corpus and DB usage. |
| S3 | Private bucket, tenant-prefixed keys, blocked public access. |
| Bedrock | Titan V2 embeddings and low-cost available Nova model; verify region and quotas. |
| IAM / networking | Least-privilege instance role, SSH restricted to your IP, HTTP/HTTPS only; internal DB. |
| Caddy / CloudWatch / Budgets | TLS with configured DNS, health logs, cost monitoring and alerts. |

### Deployment sequence

1. Confirm student credit balance, expiry, eligible services and whether hosting is persistent. Learner Lab sessions may not provide an always-on demo. Verify Bedrock access and model availability in the chosen region (Mumbai preferred); test one request for each model.
2. Create private S3 and IAM role. Provision EC2/EBS after reviewing the pricing calculator; check ARM64 image availability. Install Docker and Compose.
3. Configure environment variables, secrets, domain/DNS and HTTPS. Run migrations, seed restricted accounts and import corpus. Keep database and worker ports private; do not commit credentials or use root keys.
4. Set per-user and global query quotas, output/context token limits, request size limits and admin-only uploads. Apply timeouts and bounded retries. Set budget alerts at $5, $15 and $25; alerts are not hard spending caps.
5. Validate live /health, real QA, all tenant isolation paths and persistence after restart. Back up DB and verify restore. Record a demo video as a fallback for downtime.

### Cost and student-credit planning

Use $25–35/month as a conservative planning allowance for an ARM instance, storage, public IPv4 and light model traffic. This is not a verified Mumbai quote. $100 of eligible credits could cover roughly 2–3 months after reserving some for development, but expiry, service restrictions, taxes, traffic, CPU burst charges and DNS/domain costs may change this. Check pricing and credit terms before provisioning; never assume credits cover everything.

During development, run Compose locally and use small corpus batches. Avoid GPU VMs, RDS, OpenSearch, NAT gateways, load balancers, EKS and ECS in v0.1. Release unused resources when finished; stopping EC2 does not eliminate all charges. If Bedrock is unavailable, use an approved provider adapter for development and clearly disclose the difference in the demo.

## 7. Four-day execution plan and Claude Code workflow

| Day | Work and exit criterion |
|---|---|
| 1 · Foundation (6–8h) | Verify AWS access; repo, DB migrations, seed users, tenant-scoped data model; import IBM smoke set; split, embed and retrieve. Exit: real documents searchable locally. |
| 2 · RAG (6–8h) | FTS, RRF, LangGraph workflow, citations, abstention, S3 worker, authorization and integration tests. Exit: two isolated tenants, working cited answers. |
| 3 · Product (6–8h) | IBM full corpus and bounded Wix subset; benchmark script; React search/documents/playground; test and fix. Exit: measured results and working local demo. |
| 4 · Release (6–8h) | EC2, HTTPS, quotas, live smoke tests, README, demo video and résumé. Exit: working link, reproducible repository and documented limitations. |

Fallback: index smaller labeled subsets of both datasets, use a CLI benchmark rather than a full evaluation dashboard and defer GitLab, RAGAS, LangSmith and advanced styling. Preserve authorization, testing, HTTPS and honest measurement. Four days is a target, not a guarantee.

### Claude Code development contract

Save this Markdown file as `docs/MVP_PLAN.md`. Create `CLAUDE.md` with these persistent instructions:

- Read the MVP plan; stay within scope. Use LangChain and LangGraph explicitly. No autonomous agents, Redis, Kubernetes or microservices in v0.1.
- Before edits: propose the approach, files, alternatives, acceptance tests and trade-offs; wait for approval. Work in small feature branches and review diffs.
- After edits: execute tests, report real output, explain code paths and complexity, record limitations and update documentation. Never fabricate benchmarks or claim features not implemented.
- Never provision paid infrastructure or expose credentials without explicit approval. Pin dependencies in a tested lockfile. Keep public demo users read-only.

### Personal ownership and interview preparation

Personally implement or review RRF, tenant-filtered SQL and evaluation metrics. Explain cosine similarity, FTS indexes, rank fusion, database transactions, job leasing, graph routing and cloud IAM. Modify a core module yourself, run tests, and record decisions in `docs/DECISIONS.md`. Review Claude-generated code and keep meaningful commits; describe AI assistance honestly if asked.

Suggested milestones: foundation → ingestion → retrieval → graph/generation → security verification → benchmark → UI → AWS release. Require passing tests and acceptance criteria before moving on.

## 8. Handoff, demo and future roadmap

### Repository structure

```
atlas/
  backend/       api/ auth/ database/ ingestion/ retrieval/
                 rag/ (state.py, graph.py, nodes.py, citations.py)
                 services/ workers/ main.py
  frontend/      src/ components/ pages/
  evaluation/    benchmark.py manifests/ results/
  scripts/       import_datasets.py seed_demo.py
  tests/         test_retrieval.py test_isolation.py test_graph.py
  infra/         Caddyfile compose.yaml
  docs/          MVP_PLAN.md ARCHITECTURE.md DECISIONS.md
  CLAUDE.md      README.md .env.example LICENSES.md
```

### Two-minute recruiter demo

| Time | Action |
|---|---|
| 0:00–0:30 | IBM workspace: answer a verified technical question and inspect citations. |
| 0:30–0:55 | Wix workspace: answer an authentic support query. |
| 0:55–1:20 | Compare three retrieval methods, ranks and measured latency. |
| 1:20–1:40 | Attempt cross-tenant canary/source access and show rejection. |
| 1:40–2:00 | Show ingestion status, actual benchmark and AWS architecture. |

### Résumé draft (only after implementation)

**Atlas — Multi-Tenant Enterprise Knowledge Retrieval Platform** | GitHub | Live Demo
*Python, FastAPI, LangChain, LangGraph, PostgreSQL, pgvector, React, AWS*

- Built a tenant-aware hybrid RAG workflow with custom reciprocal rank fusion, source citations and conditional generation using LangGraph.
- Implemented asynchronous S3-backed ingestion, Bedrock embeddings and persistent search indexes for real public enterprise documentation.
- Evaluated Recall@K, MRR and latency on labeled IBM/Wix datasets; deployed and tested a Dockerized application on AWS EC2.

Replace broad claims with measured counts and outcomes; do not claim distributed architecture or enterprise-grade security. Publish architecture, benchmarks, setup, source attribution, tests, live URL and demo video.

### After applying

v0.2: caching and parallel workers; v0.3: reranking, query rewriting and bounded corrective RAG; v0.4: connectors and document-level ACLs; v0.5: managed database, horizontal scaling and failure tests. Add agents only when a specific workflow requires them.

## References and verification

1. IBM dataset: https://huggingface.co/datasets/ibm-research/watsonxDocsQA
2. WixQA: https://huggingface.co/datasets/Wix/WixQA
3. GitLab: https://handbook.gitlab.com/
4. LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
5. Bedrock integration: https://docs.langchain.com/oss/python/integrations/chat/bedrock
6. AWS pricing calculator: https://calculator.aws/ ; pgvector: https://github.com/pgvector/pgvector

Dataset cards and LangGraph/Bedrock integration references checked 16 December 2026. Model availability, credits, regional costs and the internship deadline still require verification. No application code or benchmarks have been executed as part of this plan.
