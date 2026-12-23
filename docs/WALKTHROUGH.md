# Atlas walkthrough

How Atlas works, explained file by file, one section per milestone. It is kept up to date as
the code changes; when they disagree, the code wins and this file gets fixed.

- **Evidence** (acceptance criteria, command output, measured numbers) lives in
  `docs/milestones/Mx_*.md`.
- **Decisions and their reasons** live in `docs/DECISIONS.md` (ADR-xxx).
- **Ownership reviews** (RRF, tenant SQL, job queue, metrics) are recorded in
  `docs/DECISIONS.md`; the sections here are what I review.

## Contents
- [M1: Foundation](#m1-foundation): repo, schema, tenant isolation, auth
- [M2: Ingestion](#m2-ingestion): parsing, chunking, embeddings, job queue, uploads
- [M3: Retrieval](#m3-retrieval): keyword, semantic, hybrid (RRF), `POST /retrieve`
- [M4: Query graph](#m4-query-graph-citations-abstention): LangGraph workflow, evidence policy,
  citations, prompt-injection defence, `POST /search`
- [M5: Security and reliability](#m5-security-and-reliability): access matrix, quotas,
  signed source links, delete, limits
- [M6: Full corpus and benchmark](#m6-full-corpus-and-benchmark): metrics, gold coverage,
  reproduction, threshold re-check
- [M7: Frontend](#m7-frontend): web UI, workspace and benchmark endpoints, Caddy
- [M8: Release](#m8-release): public demo access

---

## M1: Foundation

### How a request flows

`GET /documents` with a bearer token:

1. `HTTPBearer` extracts the token (`backend/auth/deps.py`).
2. `decode_access_token` verifies signature, algorithm, audience, issuer, expiry and required
   claims (`backend/auth/security.py`).
3. `get_tenant_context` loads the user from the database and checks that the token's org equals the
   user's real org. The result is a frozen `TenantContext`.
4. The endpoint (`backend/api/documents.py`) passes that context to
   `list_documents(db, tenant, ...)` (`backend/services/documents.py`), which filters by
   `organization_id` in SQL.
5. Pydantic response models (`backend/api/schemas.py`) whitelist the fields that leave the API.

### Code walkthrough

#### 1. `pyproject.toml`: project setup
One uv project at the repo root covers `backend/`, `scripts/` and `tests/`, so they share one
environment.
- `requires-python = ">=3.12,<3.13"`: some packages used later (onnxruntime, PyMuPDF) don't
  support 3.14 yet (ADR-010).
- Dependencies are listed without versions; `uv.lock` pins the exact versions. Installed:
  FastAPI 0.168, SQLAlchemy 2.1, psycopg 3.3, Alembic 1.20, PyJWT 2.15, argon2-cffi 25.1.
- Ruff rules include `S` (Bandit security checks: hard-coded passwords, `assert` in production
  code). Tests are exempt from those two.
- mypy runs in `strict` mode: every function needs type annotations.

#### 2. `backend/config.py`: settings
```python
class Settings(BaseSettings):
    postgres_user: str
    postgres_password: SecretStr
    jwt_secret: SecretStr = Field(min_length=32)
```
- **No secret has a default.** If one is missing, the app refuses to start instead of running
  with a weak placeholder.
- **`SecretStr`** prints as `**********` in logs and reprs; `.get_secret_value()` must be called
  explicitly to read it.
- **`database_url(database=None)`** builds the URL from parts with SQLAlchemy's `URL.create`,
  which escapes special characters in the password. Separate parts (not one `DATABASE_URL`) let
  Compose override only host and port inside its network (`db:5432` instead of `localhost:5433`).
- **`@lru_cache get_settings()`** reads settings once per process. FastAPI uses it as a
  dependency, so tests can override it.
- `embedding_dim = 384` is recorded for M2; changing the model means a migration and a reindex.

#### 3. `backend/database/session.py`: connections
- `get_engine()` is cached: one connection pool per process. `pool_pre_ping=True` tests a pooled
  connection before use, which is why the API recovered after a database restart.
- `get_db()` is a FastAPI dependency that **yields** one session per request; the `with` block
  closes it even when the request fails.
- Synchronous by design (ADR-004).

#### 4. `backend/database/models.py`: the schema (core of tenant isolation)

**Enums and CHECK constraints**
```python
class Role(StrEnum): ADMIN = "admin"; MEMBER = "member"
CheckConstraint(_check_in("role", Role), name="ck_users_role")   # role IN ('admin','member')
```
Statuses are plain text, and the database restricts allowed values. This was chosen over Postgres
ENUM types because adding a value to an ENUM later is an awkward migration, while a CHECK
constraint is easy to change. `_check_in` builds the SQL from the Python enum, so the two lists
cannot drift apart.

**`users`**
- `email` is unique and must be lowercase (`CHECK email = lower(email)`). Login lowercases the
  input, so `Foo@X` and `foo@x` can't become two accounts.
- Each user belongs to exactly one `organization_id` (ADR-005).

**`documents`**
```python
UniqueConstraint("organization_id", "source_id")   # one copy of a source per tenant
UniqueConstraint("organization_id", "id")          # exists only to be a foreign-key target
```
The second constraint looks redundant (`id` is already unique), but Postgres only allows a foreign
key to point at columns covered by a unique constraint, and the composite key below needs
`(organization_id, id)`.

**`chunks`: the key isolation rule**
```python
ForeignKeyConstraint(["organization_id", "document_id"],
                     ["documents.organization_id", "documents.id"],
                     name="fk_chunks_document_same_org", ondelete="CASCADE")
```
A plain `document_id → documents.id` key would let a chunk carry `organization_id = A` while
pointing at one of B's documents; a search filtered on `chunks.organization_id = A` would then
return B's text. With the composite key the pair (org, document) must match a real document row,
so **the database itself makes that leak impossible**, whatever bug the application has.
`ON DELETE CASCADE` removes a document's chunks and jobs with it.

```python
embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
fts_english = mapped_column(TSVECTOR, Computed("to_tsvector('english'::regconfig, text)", persisted=True))
fts_simple  = mapped_column(TSVECTOR, Computed("to_tsvector('simple'::regconfig, text)",  persisted=True))
```
- `Vector(384)` is the pgvector column for bge-small; `NOT NULL` because chunks are saved only
  after they are embedded.
- The two **generated columns** are computed by Postgres from `text` on every write; the app never
  sets them.
  - `english` stems words: "deploying" is stored as "deploy" and matches "deployment".
  - `simple` keeps words verbatim, so identifiers like `--max-tokens` survive (ADR-007).
  - The `::regconfig` cast makes the expression immutable, which generated columns require.
- Indexes: GIN on both search columns; `(organization_id, document_id)`, because every query
  filters on the tenant. **No vector index on purpose**: exact search first, measure, then decide
  (ADR-006).

**`ingestion_jobs`** has the same composite foreign key, plus `attempts <= max_attempts` and a
lease timestamp for M2's worker.

#### 5. Migrations: `migrations/env.py`, `versions/0001_initial_schema.py`
- `env.py` uses the URL a test passes in (`config.attributes["database_url"]`), otherwise the app
  settings. Online only; offline SQL generation is refused explicitly.
- `0001` is **hand-written**, because autogenerate doesn't reliably handle composite keys,
  generated columns or the `vector` extension. It:
  - runs `CREATE EXTENSION IF NOT EXISTS vector`;
  - creates the tables, with server-side UUIDs (`gen_random_uuid()`);
  - has a `downgrade()` that drops everything in reverse dependency order, then the extension.
- A hand-written migration can drift from the models. `test_models_match_migration` catches that
  by running Alembic's schema comparison against the migrated database and expecting zero
  differences.

#### 6. `backend/auth/security.py`: passwords and tokens
```python
_hasher = PasswordHasher()                      # Argon2id
_DUMMY_HASH = _hasher.hash("atlas-dummy-...")

def verify_password(password_hash: str | None, password: str) -> bool:
    candidate = password_hash if password_hash is not None else _DUMMY_HASH
    try: _hasher.verify(candidate, password)
    except (VerificationError, InvalidHashError): return False
    return password_hash is not None
```
- **Argon2id** is deliberately slow and memory-hungry, so guessing passwords from a stolen hash is
  expensive.
- **The dummy hash prevents a timing leak.** Without it, an unknown email returns almost instantly
  while a known one takes ~50 ms to verify, letting an attacker learn which emails have accounts.
  Both paths now run one full Argon2 check. The last line ensures an unknown user can never
  succeed, even with the dummy password.

```python
payload = {"sub": user_id, "org": org_id, "iss": "atlas", "aud": "atlas-api", "iat": now, "exp": now + 60min}
jwt.decode(token, secret, algorithms=["HS256"], audience=..., issuer=...,
           options={"require": ["sub","org","iss","aud","iat","exp"]})
```
- **`algorithms=["HS256"]` is a fixed list.** It blocks two classic attacks: an unsigned
  `alg: none` token, and a token re-signed with a different algorithm.
- `require` rejects tokens missing any claim; `aud` and `iss` stop tokens issued for another
  service from being accepted.
- Every failure raises one `InvalidTokenError`, so callers cannot reveal why a token failed.

#### 7. `backend/auth/deps.py`: where the tenant is decided
```python
@dataclass(frozen=True)
class TenantContext: user_id; organization_id; role

def get_tenant_context(credentials, db, settings) -> TenantContext:
    claims = decode_access_token(settings, credentials.credentials)
    user = db.get(User, claims.user_id)
    if user is None or user.organization_id != claims.organization_id:
        raise _unauthorized()
    return TenantContext(user.id, user.organization_id, Role(user.role))
```
- **The only place a tenant is derived.** Endpoints never read an organization from the request;
  they receive this object.
- The token is a signed pointer to a user, and **the database decides the tenant**. A deleted or
  moved user's old token stops working immediately.
- `frozen=True` makes it read-only, so later code (including M4's query graph) cannot change its
  tenant.
- `require_admin` returns 403 for members. `CurrentTenant` / `AdminTenant` are type shortcuts, so
  an endpoint declares its access level in its signature.

#### 8. `backend/services/documents.py`: tenant-scoped queries
```python
def list_documents(db, tenant: TenantContext, *, limit, offset):
    select(Document).where(Document.organization_id == tenant.organization_id)
                    .order_by(Document.created_at.desc(), Document.id)
```
- `tenant` is a **required argument**, and CLAUDE.md forbids unscoped helpers, so a query that
  forgets the tenant stands out in review.
- `Document.id` as a second sort key makes the order deterministic: paging never repeats or skips
  a row.
- **Cost:** the tenant filter uses the indexes behind the `(organization_id, ...)` unique
  constraints; Postgres then sorts only that tenant's rows. Fine at this size.

#### 9. API: `schemas.py`, `health.py`, `auth.py`, `documents.py`, `main.py`
- **`schemas.py`**: Pydantic response models whitelist outgoing fields; `password_hash` is in none
  of them. `from_attributes=True` lets them read ORM objects.
- **`health.py`** (public): `SELECT extversion FROM pg_extension WHERE extname='vector'` proves the
  database is reachable and pgvector installed. Returns 503 "degraded" otherwise; the Compose
  healthcheck relies on it.
- **`auth.py`**: lowercases and trims the email; loads user and organization in one query
  (`joinedload`); always runs exactly one Argon2 check. Wrong password and unknown email return
  the identical 401 (a test asserts this). The response includes the workspace name and slug for
  the M7 workspace indicator.
- **`documents.py`**: tenant from `CurrentTenant`; page size bounded with `Query(ge=1, le=200)`.
  Returns an empty list until M2 adds ingestion.
- **`main.py`**: a `create_app()` factory, so each test gets a fresh app with its own dependency
  overrides.

#### 10. Scripts
- **`seed_demo.py`**: creates `ibm-demo` and `wix-demo`, each with `admin@...atlas.local` and
  `member@...atlas.local`. Idempotent (looks up by slug/email, then creates or updates).
  Passwords come from `.env` (pydantic-settings, 12-character minimum). `seed()` takes the session
  as an argument so tests can call it directly.
- **`init_env.py`**: generates the secrets. Creates the file with `O_CREAT | O_EXCL, 0o600`, so it
  can never overwrite an existing `.env` and is owner-only from the moment it exists. Prints only
  variable names.

#### 11. Infrastructure
**`infra/backend.Dockerfile`**
- Copies `pyproject.toml` + `uv.lock` first and runs `uv sync --frozen --no-dev`: dependencies get
  their own cached layer, so code changes rebuild in seconds.
- `--frozen` fails the build if the lockfile doesn't match, so the image always has exactly the
  tested versions.
- Runs as an unprivileged user (uid 10001). Both base images exist for amd64 and arm64 (M8's ARM
  server).

**`infra/compose.yaml`**
- `x-backend: &backend` is a YAML anchor: `migrate` and `api` share one build/env definition.
- Startup order: **db healthy → migrate must exit 0 → api starts**. A failed migration keeps the
  API from serving an old schema.
- Ports bound to `127.0.0.1` only (database on 5433, because a local Postgres uses 5432).
- Data lives in the `pgdata` named volume, which survives restarts.

**`.gitignore` / `.dockerignore`**: `.env` is excluded from both git and the Docker image.

#### 12. Tests
**`conftest.py`**
- `test_engine` (once per run): drops and recreates `atlas_test`, then applies the **real Alembic
  migration**, so tests use the production schema rather than one built from the models.
- `db` (per test): a session inside a transaction rolled back afterwards:
  ```python
  connection.begin()
  Session(bind=connection, join_transaction_mode="create_savepoint")
  ...
  outer.rollback()
  ```
  Every test sees a clean database without recreating it. Code that calls `commit()` (like the
  seed) only commits a savepoint inside that transaction.
- `client` replaces the app's `get_db` with this session, so HTTP requests see the test's data.
- Factories (`make_org`, `make_user`, `make_document`, `auth_header`) keep tests short.

**`test_auth.py`**: `_token(**overrides)` builds tokens by hand, breaking one property at a time
(expired, wrong secret, `alg: none`, wrong audience/issuer, deleted user, token claiming another
org); each must return 401.

**`test_isolation.py`**: the `two_tenants` fixture gives each tenant a canary document whose title
would be obvious if it leaked. Tests check that each user lists only their own canary; that
`?organization_id=<B>` or an `X-Organization-Id` header changes nothing; that the composite keys
reject cross-tenant chunks and jobs (`IntegrityError` matched by constraint name); that
`source_id` is unique within a tenant but may repeat across tenants; and that Postgres fills the
search columns (`deploy` stemmed vs `deploying` verbatim). `db.begin_nested()` around each
expected failure keeps the test session usable afterwards.

**`test_migrations.py`**: on its own scratch database, the upgrade → downgrade → upgrade round trip
plus the models-vs-migration comparison.

**`test_health.py` / `test_seed.py`**: `/health` reports a pgvector version and needs no token;
seeding twice leaves 4 users, all able to log in to the right workspace with the right role.

---

## M2: Ingestion

### Data flow

```
dataset import / POST /documents
   └─ register_source: hash → dedup → storage.put → document row → job row (queued)
worker loop
   ├─ claim_next      (FOR UPDATE SKIP LOCKED, lease, attempts+1, commit)
   ├─ storage.get → parse → pack + split → embed      (no locks held: the slow part)
   └─ one transaction: lock_claim (fencing) → replace_chunks → mark_succeeded → commit
      on error: record_failure → queued again, or failed when attempts are used up
```

### `backend/config.py`: new settings
Model name/revision/dimension/batch size, `model_dir`, chunk sizes (450 target, 50 overlap,
510 ceiling), storage backend (`local`/`s3`), upload limit (10 MB), job lease (300 s), max
attempts (3), worker poll interval. All overridable by environment variables.

### `backend/ingestion/model_files.py`: pinned model download
`snapshot_download(repo_id="BAAI/bge-small-en-v1.5", revision=<sha>, allow_patterns=...)`
fetches only the needed files into `data/models/bge-small-en-v1.5@<sha12>/`. If they already
exist, nothing is downloaded. `include_weights=False` fetches only the tokenizer (used by fast
tests). It has no dependency on database settings, so the Docker build can run it
(`RUN python /tmp/model_files.py`), which bakes the weights into the image; the image then sets
`HF_HUB_OFFLINE=1`.

### `backend/ingestion/tokens.py`: exact token counting
Loads the same revision's `tokenizer.json` with truncation and padding **disabled**, so `count()`
returns the true length (`add_special_tokens=False`, so the +2 for `[CLS]`/`[SEP]` is why the
ceiling is 510). `split_by_tokens()` is the last-resort splitter: it cuts on the tokenizer's
character offsets, so it never drops or alters text.

### `backend/ingestion/embeddings.py`: LangChain `Embeddings` over fastembed
- `_register_model()` tells fastembed how to run the official files: CLS pooling,
  normalization, `onnx/model.onnx`. Guarded by a lock so it runs once per process.
- `BgeEmbeddings` loads the model **lazily** on the first real call (`embed_documents([])` does
  not load it). That keeps an idle worker small (ADR-011).
- `embed_documents` → `passage_embed` (no prefix). `embed_query` → `query_embed` with
  `"Represent this sentence for searching relevant passages: "` prepended, because fastembed adds
  no prefix itself.
- Vectors are unit length, so cosine similarity is a dot product (useful in M3).

### `backend/ingestion/parsing.py`: bytes → sections
Each `Section` has `text`, an optional `page` (PDF) and an optional `heading` path.
- **Markdown:** a heading regex starts a new section and maintains a heading stack
  ("Deploying > Batch jobs"). The heading text stays in its section so keyword search finds it.
  Lines inside fenced code blocks are never treated as headings. Backslash escapes are removed.
- **HTML:** a stdlib `HTMLParser` subclass skips `script/style/noscript/template/svg`, inserts
  newlines at block tags, and turns `h1–h3` into heading paths. No extra dependency.
- **Text:** strict UTF-8 (rejects invalid bytes and NUL bytes, which signal binary files), BOM
  removed.
- **PDF:** must start with `%PDF-`; encrypted PDFs rejected; one section per page with its
  1-based number; empty pages skipped without renumbering; a PDF with no text at all (scanned) is
  rejected, since OCR is out of scope.
- `_normalize` unifies line endings, removes trailing spaces, keeps at most one blank line.

### `backend/ingestion/splitting.py`: pack, then split (LangChain)
1. `_pack` merges consecutive sections on the **same page** while the combined text stays within
   450 tokens. The packed section is labelled with the longest shared heading path
   (`_common_heading(["Glossary > C", "Glossary > D"]) == "Glossary"`).
2. Each packed section becomes a LangChain `Document` with page/section metadata, and
   `RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=50, length_function=count)`
   splits anything larger, preferring `\n\n`, then `\n`, `. `, space, character.
3. `_enforce_ceiling` drops fragments with no letter or digit and re-splits anything over 510
   tokens. This matters because token counts are not additive: pieces measured separately can be
   longer once joined.

### `backend/ingestion/storage.py`: local disk or S3
- `object_key(org, doc, sha256, ext)` = `"<org>/<doc>/<sha256[:16]><ext>"`: tenant-prefixed and
  content-addressed, so a new version never overwrites a file the worker might be reading.
- `LocalStorage` resolves every key and refuses anything outside its root (`../`, absolute
  paths). It writes to a temp file and renames it, so readers never see half a file.
- `S3Storage` writes with `ServerSideEncryption="AES256"` and maps a missing key to
  `StorageError`. In production, credentials come from the EC2 instance role, never from `.env`.

### `backend/ingestion/registration.py`: dedup and enqueue
`register_source()` locks the `(organization_id, source_id)` row (`FOR UPDATE`, so two concurrent
uploads of the same source serialize), then:
- unchanged content and not failed → returns `Registration(doc, job=None)`: no file, no job;
- new or changed → stores the file, updates the row and enqueues a job. An already indexed
  document keeps status `indexed` while it is re-indexed, so it stays searchable.
Used by both the upload API and the dataset importer, so they can't drift apart.

### `backend/ingestion/jobs.py`: the job queue in depth

The queue is a plain table, `ingestion_jobs`. A job moves through these states:

```
queued --claim--> running --success--> succeeded
                     |--error, attempts left--> queued (retried)
                     |--error, no attempts left--> failed
                     |--worker dies, lease expires--> claimable again (or failed if no attempts left)
```

**1. Claiming a job (`_CLAIM_SQL`, `claim_next`).** One SQL statement, two parts:

```sql
WITH next AS (
    SELECT id FROM ingestion_jobs
    WHERE attempts < max_attempts
      AND (state = 'queued' OR (state = 'running' AND lease_expires_at < now()))
    ORDER BY created_at, id
    LIMIT 1
    FOR UPDATE SKIP LOCKED
)
UPDATE ingestion_jobs AS j
SET state = 'running', attempts = j.attempts + 1,
    lease_expires_at = now() + make_interval(secs => :lease_seconds), updated_at = now()
FROM next WHERE j.id = next.id
RETURNING j.id, j.organization_id, j.document_id, j.attempts, j.max_attempts
```

- The `SELECT` finds the oldest job that is either waiting (`queued`) or abandoned (`running`, but
  its lease has run out because its worker died), and still has attempts left.
- `FOR UPDATE` locks that row. `SKIP LOCKED` means: if another worker has already locked it,
  don't wait, take the next one. So two workers running this at the same instant never get the
  same job and never block each other. Without `SKIP LOCKED` the second worker would wait for the
  first one's lock and then claim the job a second time.
- The `UPDATE` marks it `running`, adds 1 to `attempts` and sets a lease (default 300 s), all in
  the same statement, so there is no gap between finding and claiming.
- `claim_next` then **commits immediately**. Until the commit, other workers can't see the lease.
  After it, the worker holds no lock at all while it does the slow work (read the file, parse,
  split, embed). Holding a row lock for a minute of embedding would be a bad idea.
- It also moves a *new* document to `processing`. An already `indexed` document stays `indexed`:
  its previous chunks remain searchable until the new ones replace them (fixed in M2, see
  problem 6 in the M2 notes).

**2. Why a lease.** A worker can die at any moment (out of memory, `kill -9`, the host reboots).
Nothing would ever change the job back from `running`. The lease is the deadline: once
`lease_expires_at` is in the past, the claim query treats the job as claimable again. That is
acceptance test 3 (`test_killed_worker_job_is_recovered_after_lease_expiry`).

**3. Fencing: the problem leases create.** A worker isn't always dead when its lease expires. It
might just be slow (a long GC pause, a huge document). Timeline:

```
t=0     worker A claims job 7            attempts = 1, lease until t=300
t=300   lease expires (A is still busy)
t=301   worker B claims job 7            attempts = 2, lease until t=601
t=310   A finishes and wants to write its chunks
```

Without protection, A and B would both write chunks. `attempts` is the **fencing token**: each
claim gets a new, larger number, and only the holder of the current number may write.
`lock_claim()` runs at the start of A's write transaction:

```python
select(IngestionJob.id).where(
    IngestionJob.id == job.id,
    IngestionJob.state == "running",
    IngestionJob.attempts == job.attempts,   # A remembers 1, the row now says 2
).with_for_update()
```

No row matches, so A gets `LeaseLostError`, rolls back and writes nothing. B's write later
matches (`attempts = 2`) and succeeds. `with_for_update()` also locks the row until A's
transaction ends, so the check and the chunk writes can't interleave with B's.
`mark_succeeded` and `record_failure` include the same `attempts = <mine>` condition.
`test_stale_worker_cannot_commit_after_takeover` proves this, and deleting the check makes it fail.

**4. Writing results (worker `_process`).** One transaction: `lock_claim` → reload the document
→ if a newer version was registered meanwhile (its storage key changed), finish this job without
writing ("superseded"), because the newer version has its own job → `replace_chunks` (delete old
chunks, insert new ones) → `mark_succeeded` → commit. Either all of it happens or none of it.

**5. Failures (`record_failure`).**
- *Permanent* errors (`DocumentParseError`, `IndexingError`: a corrupt PDF, a scanned PDF with no
  text) can't succeed on retry, so the worker treats the current attempt as the last one and the
  job fails at once.
- *Transient* errors (anything else: model crash, I/O, database) put the job back to `queued`
  until `attempts` reaches `max_attempts` (3), then `failed`, and the document is marked `failed`.
  `last_error` stores the error (truncated) for `GET /jobs/{id}`.
- Retries are immediate, without backoff. Acceptable for a demo-scale queue (ADR-013).

**6. The last-attempt crash (`fail_exhausted_leases`).** If the *third* attempt's worker dies,
the claim query skips the job (`attempts < max_attempts` is false), so it would sit in `running`
forever. Each worker loop first runs one `UPDATE` that fails jobs whose lease expired with no
attempts left, and marks their documents `failed`.

**7. Ordering.** `ORDER BY created_at, id` is FIFO between transactions. `created_at` is the
*transaction* start time, so jobs enqueued together (one dataset import) tie and are processed in
id order, which is effectively random.

**Questions to be able to answer:**
- What happens if two workers start at the same time with one job in the queue?
- Why does `claim_next` commit before parsing instead of after?
- A worker's lease expired but it is still running. Walk through what stops it from overwriting
  the newer worker's result.
- Why isn't a lease alone enough, and why is `attempts` a usable fencing token?
- What happens when the final attempt crashes?

### `backend/ingestion/pipeline.py`: prepare and write
- `prepare_chunks()` does parse → split → embed in memory and checks the vector count and size.
  Nothing touches the database, so no locks are held during the slow part.
- `replace_chunks()` deletes the document's old chunks and inserts the new ones in the caller's
  transaction. Commit swaps them atomically; rollback leaves the old ones (tested).

### `backend/workers/ingest.py`: the worker
`run_once()`: recover exhausted leases → claim → `_process` → handle errors.
- `_process` reads the file **outside** a transaction, prepares the chunks, then opens one
  transaction: `lock_claim` → reload the document → if a newer version was registered meanwhile,
  mark this job done without writing ("superseded") → `replace_chunks` → `mark_succeeded`.
- **Permanent errors** (`DocumentParseError`, `IndexingError`) fail immediately; any other
  exception is **transient** and retried.
- `main()` handles SIGTERM/SIGINT by finishing the current job, then stopping (Compose gives it
  60 s). `--until-empty` exits when the queue is empty, which is how imports are run.

### API: `backend/api/documents.py`, `jobs.py`, `limits.py`, `deps.py`
- `POST /documents` (`AdminTenant`, so members get 403):
  1. `_safe_filename` keeps only the base name and removes control characters
     (`../../etc/notes.txt` → `notes.txt`);
  2. the extension must be allowed, otherwise 415;
  3. it reads at most `max_upload_bytes + 1` bytes, so anything larger is a 413;
  4. `_check_content`: PDFs must start with `%PDF-`; text must be non-empty UTF-8 without NUL
     bytes; otherwise 415;
  5. `register_source` with the tenant's `organization_id` (never a form field), then commit.
  It returns 202 with the job id, or **200** with `deduplicated: true` and no job.
- `GET /jobs/{id}`: tenant-scoped lookup; another tenant's job is a **404**, not a 403.
- `MaxBodySizeMiddleware` rejects requests whose `Content-Length` is too large **before** the body
  is read, because FastAPI otherwise spools the whole multipart upload to disk first. Chunked
  bodies without a length are still bounded by the endpoint check, and by Caddy in M8.
- `get_storage()` is a dependency, so tests swap in `MemoryStorage`.

### Scripts
- `inspect_datasets.py`: records each config's revision, license, splits, row counts, features
  and a truncated example to `evaluation/manifests/dataset_inspection.json`.
- `import_datasets.py`: loads at **pinned revisions**; imports corpus documents only (QA labels
  never enter the searchable corpus); IBM smoke set = gold documents of the 45 **train** questions
  (34 unique) + 16 seeded random documents; writes a manifest of exactly what was imported.
  `datasets` lives in a separate `data` dependency group, so it is not in the Docker image.
- `reindex.py`: queues re-indexing for a workspace (or all). It is the tool for any chunking or
  model change, since content-hash dedup would otherwise skip unchanged documents.

### Infrastructure
- **Dockerfile:** model baked in at its pinned revision, then `HF_HUB_OFFLINE=1`; container uid
  1000 via `APP_UID` (ADR-014).
- **compose.yaml:** new `worker` service (same image, `python -m backend.workers.ingest`,
  `stop_grace_period: 60s`); `../data/storage` bind-mounted into api and worker so uploads,
  imports and indexing share files in development.

### Tests (96 in total)
- `fakes.py`: `FakeEmbeddings` (deterministic hashed bag-of-words, normalized),
  `FailingEmbeddings`, `SlowEmbeddings`, `MemoryStorage`.
- `conftest.py`: real-tokenizer `splitter`; `committed_sessions`, which really commits (needed
  to test multiple connections) and truncates afterwards.
- `test_parsing.py`, `test_splitting.py`, `test_embeddings.py` (real model), `test_storage.py`
  (moto, no AWS), `test_jobs.py` (SKIP LOCKED with two connections, leases, fencing, retries),
  `test_worker.py` (end to end, atomic replace, status during re-index, permanent vs transient
  failures, PDF pages, and
  the **real kill test** via `tests/helpers/crashing_worker.py`), `test_upload_api.py`.

---

## M3: Retrieval

### Data flow

```
POST /retrieve {query, method, top_k}          (backend/api/retrieve.py)
   └─ CurrentTenant: org from the verified token + DB user (never from the body: extra="forbid")
   └─ service.retrieve                           (backend/retrieval/service.py)
        ├─ semantic/hybrid: count tokens (prefix + query) ≤ 510, else 422
        ├─ keyword:  keyword.search  → top 20 ChunkHits  (FTS, english + simple, ts_rank_cd)
        ├─ semantic: embed_query → semantic.search → top 20 ChunkHits (exact cosine, pgvector)
        ├─ hybrid:   reciprocal_rank_fusion(keyword ids, semantic ids) → top_k
        └─ timings: perf_counter around each stage
   └─ response: rank, chunk/document IDs, source, title, page/section, excerpt, score, per-list ranks
```

Every SQL statement has `WHERE c.organization_id = :organization_id`, and the value always comes
from `TenantContext`. What is searchable is decided by the chunks table alone: a document has
chunks only after a successful indexing run, and a re-index swaps them atomically (M2), so there
is no extra filter on document status.

### `backend/retrieval/hits.py`: one row shape for both methods
`ChunkHit` carries what the response and M4 need: chunk and document IDs, source ID/URL, title,
page, section, full text and a `score`. The score's meaning depends on the method (ts_rank_cd vs
cosine similarity) and the two are **not comparable**, which is the whole reason hybrid fuses ranks
instead of scores.

### `backend/retrieval/keyword.py`: full-text search (yours to review)

```sql
WITH q AS (
    SELECT websearch_to_tsquery('english', :query) AS english,   -- (1)
           websearch_to_tsquery('simple', :query) AS simple
)
SELECT c.id AS chunk_id, c.document_id, d.source_id, d.source_url, d.title,
       c.page, c.section, c.text,
       ts_rank_cd(c.fts_english, q.english) + ts_rank_cd(c.fts_simple, q.simple) AS score  -- (2)
FROM q, chunks AS c
JOIN documents AS d ON d.organization_id = c.organization_id AND d.id = c.document_id  -- (3)
WHERE c.organization_id = :organization_id                                             -- (4)
  AND (c.fts_english @@ q.english OR c.fts_simple @@ q.simple)                         -- (5)
ORDER BY score DESC, c.id                                                              -- (6)
LIMIT :limit
```

1. The query text is parsed **twice**. `english` stems words and drops stopwords ("deploying
   models" → `'deploy' & 'model'`); `simple` keeps every word as written. `websearch_to_tsquery`
   never raises on user input: quotes make phrases, `or` is OR, everything else is AND. The CTE
   computes both once instead of per row.
2. `ts_rank_cd` (cover density) rewards chunks where the query terms appear close together. A
   column that doesn't match contributes 0, so a chunk that matches both ways ranks higher. This
   is not BM25: no IDF, no length saturation.
3. The join brings in title and source. Joining on **both** organization and document ID
   mirrors the composite foreign key, so this join can never cross tenants.
4. **The tenant predicate.** Bound from `tenant.organization_id`, never from the request.
   Removing it makes the keyword and hybrid canary tests fail (checked).
5. A chunk matches if either column matches. Both columns have GIN indexes (M1). `EXPLAIN` on
   the live corpus shows a `BitmapOr` of both index scans, then the tenant filter on the
   matching rows only, so Postgres doesn't read every chunk.
6. `c.id` breaks score ties, so the same query always returns the same order (RRF depends on
   stable ranks).

`to_search_text()` removes dashes at the start of a word before the query reaches Postgres.
`websearch_to_tsquery` treats `-word` as NOT, so `-verbose` would return every chunk *without*
"verbose". Hyphens inside words (`ibm-watsonx-ai`) are untouched. If nothing is left (`--`,
blank), the function returns `[]` without querying.

**Complexity:** GIN lookups per query term, then ranking only the matching rows; sorting is over
the matches (top-N heap with `LIMIT`).

### `backend/retrieval/semantic.py`: vector search (yours to review)

```sql
SELECT c.id AS chunk_id, ..., c.embedding <=> CAST(:query_vector AS vector) AS distance  -- (1)
FROM chunks AS c
JOIN documents AS d ON d.organization_id = c.organization_id AND d.id = c.document_id
WHERE c.organization_id = :organization_id                                              -- (2)
ORDER BY distance, c.id                                                                 -- (3)
LIMIT :limit
```

1. `<=>` is pgvector's cosine distance (0 = same direction). Vectors are L2-normalized (M2), so
   this equals `1 - dot product`; Python turns it into similarity `1 - distance` for the
   response. `bindparam(..., type_=Vector(384))` sends the list as a pgvector literal; the
   `CAST` makes the type explicit.
2. **The tenant predicate**, same rule as keyword. Removing it makes the semantic and hybrid
   canary tests fail (checked).
3. Nearest first; `c.id` breaks exact ties.

**Why exact and not HNSW (ADR-006):** there is no ANN index on `embedding`, so Postgres computes
the distance for every chunk of the tenant and returns the true top 20. An HNSW index searches
approximately *first* and filters by tenant *afterwards*, so a small tenant could get fewer than
20 results. A wrong-length vector is rejected in Python before any SQL runs.

**Complexity:** O(chunks of the tenant × 384) per query: a linear scan (~10–20k chunks here).

### `backend/retrieval/rrf.py`: Reciprocal Rank Fusion (yours to review)

```python
ranks: dict[uuid.UUID, dict[str, int]] = {}
for name, chunk_ids in ranked_lists.items():                          # (1)
    for rank, chunk_id in enumerate(chunk_ids, start=1):              # (2)
        ranks.setdefault(chunk_id, {}).setdefault(name, rank)         # (3)

fused = [
    FusedHit(chunk_id, math.fsum(1 / (k + r) for r in per_list.values()), per_list)  # (4)
    for chunk_id, per_list in ranks.items()
]
fused.sort(key=lambda hit: (-hit.score, hit.chunk_id))                # (5)
return fused if top_n is None else fused[:top_n]                     # (6)
```

1. Input is a mapping `{"keyword": [ids...], "semantic": [ids...]}`, each list best first. The
   names are kept so the response can show `keyword_rank` and `semantic_rank`.
2. Ranks start at **1**, as in the formula `1 / (k + rank)`.
3. Collects, per chunk, its rank in each list. The outer `setdefault` merges a chunk that
   appears in both lists (**dedup across lists**). The inner `setdefault` keeps the **first**
   rank if a list repeats a chunk (**dedup within a list**). A list that doesn't contain the
   chunk simply has no entry, so it **contributes 0**.
4. The score is the sum of `1/(k + rank)` over the lists that contain the chunk; `k = 60`. With
   k = 60, rank 1 vs rank 2 is 1/61 vs 1/62, so being found by both methods beats being first in
   only one (2 × ~1/61 > 1/61). `math.fsum` adds exactly, so a chunk with ranks (1, 2) and one
   with ranks (2, 1) get bit-identical scores and tie properly.
5. Highest score first; **ties broken by chunk ID**, so the output doesn't depend on input order
   (tested with swapped inputs).
6. `top_n` keeps the best 5 by default (the starting context for M4).

**Example** (`test_hand_computed_scores_and_order`): keyword `[A, B, C]`, semantic `[B, D]`
→ B = 1/62 + 1/61 ≈ 0.03252, A = 1/61 ≈ 0.01639, D = 1/62 ≈ 0.01613, C = 1/63 ≈ 0.01587, so
the order is B, A, D, C.

**Complexity:** O(n log n) for n unique chunks (at most 40 here).

### `backend/retrieval/service.py`: putting it together
- `Method` is `keyword | semantic | hybrid`.
- For semantic/hybrid, the query **with the BGE prefix** is token-counted first; over 510
  raises `QueryTooLongError` (→ 422). Otherwise fastembed would truncate silently. Keyword
  queries don't touch the model, so they skip the check and never load it.
- Each stage is timed with `time.perf_counter()`: `embed_ms`, `keyword_ms`, `semantic_ms`,
  `fusion_ms`, plus `total_ms` around everything. Stages that don't run are `None`.
- Keyword or semantic alone: the first `top_k` of that list, with the method's own score.
- Hybrid: both lists (20 candidates each) → RRF → `top_k`; the score is the RRF score. Each
  result also carries its rank in each list (`None` if absent), which makes fusion explainable
  in the UI and the benchmark.
- Candidates (20) and k (60) come from settings (`RETRIEVAL_CANDIDATES`, `RRF_K`), so M6 can vary
  them without code changes.

### API: `backend/api/retrieve.py`, `schemas.py`, `deps.py`
- `RetrieveRequest` has `extra="forbid"`: a body with `organization_id` is a 422, not silently
  ignored. `query` is stripped, 1–1,000 characters; `top_k` 1–20; `method` defaults to hybrid.
- The endpoint takes `CurrentTenant`, so any logged-in member can search their own organization
  (search is read-only); 401 without a token.
- `get_query_embedder()` creates one `BgeEmbeddings` per process; the model loads lazily on the
  first semantic query (761 ms once, then ~16–22 ms per query, measured live). Tests override it
  with `FakeEmbeddings`.
- `get_query_token_counter()` loads only the tokenizer.
- `make_excerpt()` shortens the chunk to 400 characters at a word boundary, for display only;
  the full text stays in the database for M4.

### Tests (49 new, 145 in total)
- `test_rrf.py` (8, pure Python): the RRF rules above.
- `test_retrieval.py` (22, real Postgres, fake embeddings): identifier, stemming, `-verbose`,
  `--all`, double-match ranking, empty/stopword queries, cosine order and score, dimension check,
  hybrid fusion with per-list ranks, a canary per mode, query length, timings.
- `test_retrieve_api.py` (17): 401, response shape per mode, a canary per mode over HTTP,
  `organization_id` in the body → 422, validation, token limit, `top_k`, excerpts.
- `test_retrieval_quality.py` (2, **real model**): identifier by keyword; paraphrase missed by
  keyword and found by semantic and hybrid.

Mutations checked (each must make a test fail): no tenant predicate in keyword SQL, no tenant
predicate in semantic SQL, no `simple` match, no dash handling, no ID tie-break, last instead of
first rank on duplicates.

**Questions to be able to answer:**
- Why fuse ranks and not scores? What would go wrong if you added ts_rank_cd to cosine similarity?
- What does k = 60 do? What happens with k = 1?
- Why can HNSW plus a tenant filter return fewer than k rows, and why doesn't exact search?
- Why does the keyword SQL search two tsvector columns? Give a query only `simple` finds.
- Where exactly does the organization ID come from in `POST /retrieve`, and what stops a client
  from choosing it?

---

## M4: Query graph, citations, abstention

### Data flow

```
POST /search {query, method, top_k}                 (backend/api/search.py)
   ├─ CurrentTenant (token + DB user); body has extra="forbid"
   ├─ check_query_length (semantic/hybrid ≤ 510 bge tokens, else 422)
   └─ run_query(graph, tenant, ...)                 (backend/rag/graph.py)
        START ─route_method─> keyword_search ─┐       each search node opens its OWN session
                           └> semantic_search ┴─> merge (RRF for hybrid, M3 rank_results)
        merge ─> evidence_check ─route_evidence─> abstain ──────────────────────────> END
                                               └> generate ─> validate_citations ─> END
   └─ response: answer | abstention + reason, citations (label → chunk → source), the context
      sources, evidence reason and best similarity, model, token usage, per-stage timings
```

Without `GOOGLE_API_KEY`, building the graph raises `GenerationNotConfiguredError`, which
`main.py` turns into a **503** for `/search` only; `/retrieve` keeps working.

### `backend/rag/state.py`: what flows through the graph
`QueryState` is a `TypedDict`. The endpoint fills the input (`tenant`, `query`, `method`,
`top_k`); each node returns only the keys it sets. The two retrieval branches write
**different** keys (`keyword_hits`, `semantic_hits`), so running them in parallel can't
conflict. The one shared key, `timings`, has a reducer (`merge_timings`) that merges the
dicts both branches return. `tenant` is the frozen `TenantContext` from the token: no node can
change it, and no node reads an organization ID from anywhere else.

### `backend/rag/graph.py`: the workflow

```python
def route_method(state):                       # (1)
    if state["method"] is Method.KEYWORD:  return ["keyword_search"]
    if state["method"] is Method.SEMANTIC: return ["semantic_search"]
    return ["keyword_search", "semantic_search"]

graph.add_conditional_edges(START, route_method, ["keyword_search", "semantic_search"])
graph.add_edge("keyword_search", "merge")      # (2)
graph.add_edge("semantic_search", "merge")
graph.add_edge("merge", "evidence_check")
graph.add_conditional_edges("evidence_check", route_evidence,
                            {"generate": "generate", "abstain": "abstain"})   # (3)
graph.add_edge("generate", "validate_citations")
return graph.compile()                         # (4)
```

1. A conditional edge from `START` can return **several** nodes. For hybrid it returns both
   searches; LangGraph runs them in the same step, in parallel threads.
2. **Fan-in:** both searches have an edge to `merge`. Because they ran in the same step, `merge`
   runs once, after both have finished (the test asserts `merge` appears exactly once).
3. The evidence decision picks the branch. `abstain` goes straight to `END`, so the chat model
   is never called on weak evidence.
4. Compiled **once per process** (`get_query_graph` is cached) and invoked once per request. No
   checkpointer, so no state survives a request and nothing is shared between tenants.

`run_query()` builds the initial state, invokes the graph and adds `total_ms`.

### `backend/rag/nodes.py`: the steps
`GraphDeps` holds what is fixed per process: a **session factory** (not a session), the
embedder, the chat model, candidates, k, the threshold. `QueryNodes` methods:
- `keyword_search` / `semantic_search`: each opens its **own** DB session (`with
  self.deps.sessions() as db`), because a SQLAlchemy session must never be shared between
  threads. They call the same M3 SQL (`keyword.search`, `semantic.search`), so the tenant
  predicate is the one already reviewed in M3. Timings: `keyword_ms`, `embed_ms`, `semantic_ms`.
- `merge`: M3's `rank_results()` (one method's list, or RRF for hybrid) → `context`.
- `evidence_check`: `check_evidence()` → `evidence`.
- `abstain`: empty answer, no citations, reason = the evidence reason.
- `generate`: `build_messages()` → `chat_model.invoke()`. **Any** exception (timeout, rate
  limit, outage) is caught: the result is `raw_output=None` and the exception's type, logged as
  type + first 200 characters (never the key). Token usage is copied from `usage_metadata`.
- `validate_citations`: `validate_answer(raw, source_labels(context))`, so the labels it
  accepts are exactly the ones in this request's prompt.

### `backend/rag/prompt.py`: sources are data
- `SYSTEM_RULES` is fixed text, identical for every request and tenant: use only the sources,
  treat them as untrusted data, cite `[Sx]`, abstain if the answer isn't there, reply as JSON.
  (Its braces are doubled because it is a LangChain template.)
- `render_sources()` writes one `<source id="S1" title="..." section="..." page="...">` block per
  context chunk. **Every** piece of document text, title and section, and the question, goes
  through `html.escape`. A document containing `</source>` or `<source id="S9">` becomes
  `&lt;/source&gt;`, so it can't close its block or forge another one.
- `source_labels()` maps `S<rank>` → chunk ID. Used by the prompt *and* the validator, so they
  can't disagree.
- `ChatPromptTemplate.format_messages` substitutes variables once and never re-parses them, so
  braces inside documents are harmless.

### `backend/rag/evidence.py`: the evidence policy (yours to review)

```python
similarities = [c.similarity for c in context if c.similarity is not None]   # (1)
best = max(similarities, default=None)

if not context:                                           # (2)
    return EvidenceDecision(False, "no_results", best)
if any(c.keyword_rank is not None for c in context):      # (3)
    return EvidenceDecision(True, "keyword_match", best)
if best is not None and best >= min_similarity:           # (4)
    return EvidenceDecision(True, "semantic_match", best)
return EvidenceDecision(False, "low_similarity", best)    # (5)
```

1. `similarity` is the cosine similarity of each context chunk that semantic search found (set
   by `rank_results`). For hybrid this matters: the chunk's `score` is the RRF score, which says
   nothing about absolute relevance, so the policy uses `similarity` instead. Keyword-only
   requests have none (`best` is `None`).
2. Nothing retrieved → abstain.
3. A keyword match is enough. `websearch_to_tsquery` ANDs the terms, so a match means every
   query term occurs in one chunk. Calibration: 32/45 train questions had one, 0/20 off-topic.
4. Otherwise the best similarity must reach the threshold (0.65, ADR-018).
5. Everything else → abstain. Keyword mode with no match ends here too (`best` is `None`).

The reason and `best_similarity` go into the response, so the UI and the benchmark can show
*why*. **Complexity:** O(context) = at most 10 chunks.

### `backend/rag/citations.py`: citation validation (yours to review)

```python
try:
    payload = AnswerPayload.model_validate_json(raw)        # (1)
except ValidationError:
    return _abstain("unparseable_output")
if payload.abstained:                                       # (2)
    return _abstain("model_abstained")
answer = payload.answer.strip()
labels = payload.citations + INLINE_LABEL.findall(answer)   # (3)
if not answer or not labels:                                # (4)
    return _abstain("missing_citation")
if any(label not in supplied for label in labels):          # (5)
    return _abstain("invalid_citation")
ordered = list(dict.fromkeys(labels))                       # (6)
return ValidatedAnswer(answer, [supplied[label] for label in ordered], None)
```

1. Strict Pydantic parsing: not JSON, a missing field or a wrong type (`"citations": "S1"`)
   all fail → abstain. Gemini is *asked* for this schema, but we never trust that it complied.
2. The model may decide the sources don't answer the question; that is a normal outcome.
3. Labels come from **two** places: the `citations` list and inline `[S2]` markers in the text.
   Checking only the list would let an invented `[S7]` slip through in the text (a mutation test
   shows this).
4. An answer without any citation is not shown.
5. **The core rule:** every label must be one supplied *in this request*. `supplied` comes from
   `source_labels(context)`, so a label from another request, a raw UUID or an invented `S9`
   all fail. One bad label rejects the whole answer; it is never partially shown.
6. `dict.fromkeys` removes duplicates and keeps first-appearance order; labels map back to chunk
   IDs, which the endpoint turns into title, source, page and section.

What this does **not** prove: that the cited source actually supports the sentence. That is the
manual answer-quality check in M6.

### `backend/rag/llm.py`: the only real model
`make_chat_model(settings)` refuses to build without a non-blank key (`GenerationNotConfiguredError`),
then creates `ChatGoogleGenerativeAI` with the configured model, temperature 0,
`thinking_level="minimal"`, max output tokens, timeout, retries, and JSON output with the
`AnswerPayload` schema. The key stays a `SecretStr` (a test checks it isn't in `repr`). Building it
makes no network call (checked at socket level), and every test uses `ScriptedChatModel` instead.

### API: `backend/api/search.py`
`SearchRequest`: `query` (1–1,000 chars), `method` (default hybrid), `top_k` 1–10 (context
chunks), `extra="forbid"`. The response always says whether it abstained and why; citations
carry their label and source; `sources` lists exactly the chunks the model saw; `model` and
`usage` are `null` when the model wasn't called.

### `scripts/calibrate_evidence.py`
Runs real hybrid retrieval for the 45 IBM **train** questions and 20 hand-written off-topic
questions, records keyword match and best similarity, and prints how many of each a threshold
would abstain on. The test split is never loaded. Results: `evaluation/results/`.

### Tests (49 new, 194 in total; 1 cloud test deselected)
- `test_citations.py` (17): every validation rule and the evidence policy, pure Python.
- `test_query_graph.py` (16, real Postgres, fake models): node order per route, fan-in once,
  separate sessions, abstain without a model call (no results, low similarity), invented
  citation, provider error, other tenant's chunks never in the prompt, prompt injection.
- `test_search_api.py` (16): 401, cited answer, explicit abstention, invented citation never
  shown, canary per mode, `organization_id` → 422, validation, 503 without a key while
  `/retrieve` works, the adapter refusing blank keys and hiding the key.
- `test_gemini_smoke.py` (1, `-m cloud`, needs approval): one real call with two synthetic
  sentences.

**Questions to be able to answer:**
- Why does the evidence check use `similarity` rather than the hybrid `score`?
- Why is a keyword match treated as sufficient evidence? When could that be wrong?
- Why check inline `[Sx]` labels as well as the `citations` list?
- What exactly stops a document from closing its `<source>` block?
- Why does each retrieval branch open its own session?
- What does a valid citation *not* prove?

---

## M5: Security and reliability

### What a request now passes through

```
request
 ├─ MaxBodySizeMiddleware   Content-Length > 10 MB (upload) / 64 KB (anything else) → 413, unread
 ├─ authentication          CurrentTenant / AdminTenant (token + DB user) → 401 / 403
 ├─ quota (query routes)    one atomic upsert per check → 429 + Retry-After
 ├─ tenant-scoped lookup    organization_id from the token, in SQL → 404 if not yours
 └─ work                    every SQL statement limited by statement_timeout (30 s)
```

### `backend/services/quotas.py`: counting requests (review this)

```sql
INSERT INTO usage_counters (scope, window_start, count)
VALUES (:scope, :window_start, 1)
ON CONFLICT (scope, window_start) DO UPDATE SET count = usage_counters.count + 1
RETURNING count
```

- `scope` says what is counted (`search:user:<id>`, `search:global`, `retrieve:user:<id>`);
  `window_start` is the start of the current minute or UTC day (`window_start()` rounds the Unix
  time down to a multiple of the window).
- The first request of a window inserts `count = 1`; every later one hits the primary-key
  conflict and adds 1. Postgres locks that row during the update, so two simultaneous requests
  can't both read 5 and both write 6: the parallel-threads test counts exactly 200 of 200.
- `RETURNING count` gives this request's position in the window: allowed while `count <= limit`.
  Denied requests are counted as well, so retrying doesn't help.
- When `count == 1` (a new window just started) old rows (> 2 days) are deleted, using the
  `window_start` index. That keeps the table small without a separate cleanup job.
- `enforce()` checks per-user first, then global, and stops at the first denial, so a user who
  is over their own limit doesn't use up the global quota. It commits, so the count is durable
  (and survives restarts, as the live check showed).

`backend/api/quotas.py` wraps this as FastAPI dependencies. `search_quota` (30 per user per day,
300 global per day) and `retrieve_quota` (30 per user per minute) both depend on `CurrentTenant`,
so authentication runs first: anonymous requests consume nothing.

**Complexity:** one indexed upsert per check (two for `/search`).

### `backend/api/documents.py`: one document
- `GET /documents/{id}`: `get_document(db, tenant, id)` (`WHERE organization_id = :org AND
  id = :id`), then chunk count and latest job, both also filtered by organization. Not yours →
  `None` → 404.
- `GET /documents/{id}/source`: same lookup, then a link valid for 5 minutes. S3 presigns one
  (a local computation, no request to S3). Local disk can't, so the API builds
  `/documents/{id}/source/file?user=…&org=…&expires=…&sig=…`.
- `GET /documents/{id}/source/file`: no bearer token (a browser opens it directly), so the
  signature is the credential. In order: verify the HMAC and expiry; check the signed user still
  exists **in the signed organization**; look the document up scoped to that organization; read
  the file. Every failure is the same 404. Response headers: `nosniff`, `CSP: sandbox`,
  `no-store`, `no-referrer`; HTML is always `attachment`.
- `DELETE /documents/{id}` (admin): one `DELETE ... WHERE organization_id = :org AND id = :id`
  (chunks and jobs cascade), commit, then `storage.delete_prefix("<org>/<doc>/")` removes every
  stored version. If file removal fails, the delete still stands and the orphan is logged.

### `backend/api/source_links.py`: signing (review this)
`sign()` = HMAC-SHA256 over `"user|org|document|expires"` with a key derived from the JWT secret
*for this purpose only* (`HMAC(jwt_secret, "atlas/source-link/v1")`), so a link signature can
never be confused with a token signature. `verify()` rejects expired links first, then compares
with `hmac.compare_digest`, which takes the same time whether the first or last character
differs, so an attacker can't guess a signature byte by byte from response times.

### `backend/ingestion/storage.py` additions
`delete_prefix(prefix)` (local: remove the folder; S3: list and batch-delete) and
`signed_url(...)` (S3: presign; local and the test fake: `None`).

### Limits and timeouts
- `MaxBodySizeMiddleware` now has two limits: `POST /documents` keeps the upload limit, every
  other route gets `max_json_body_bytes` (64 KB). A query is at most 1,000 characters, so a large
  body is never legitimate.
- `session.py` sets `statement_timeout` on every connection.

### The route matrix: `tests/test_route_matrix.py`
- `ROUTES` maps each `(method, path)` to its access rule (`public`, `member`, `admin`,
  `signed_link`), whether it takes a tenant-owned ID, and how to call it.
- `test_every_route_is_in_the_matrix` compares `ROUTES` with what the app really serves (via
  `iter_route_contexts`; `app.routes` hides included routers in this FastAPI version and would
  find nothing). A new endpoint without an entry fails this test, and an entry automatically
  runs through every check: bad tokens, roles, owner success, other tenant, guessed IDs.
- `tests/helpers/tenants.py` builds two committed tenants with an admin, a member, a canary
  document (stored file and chunk) and a job each.

### Tests (54 new, 248 in total)
- `test_route_matrix.py` (34): the matrix above, canaries in 3 modes × 2 query routes, signed
  link tampering.
- `test_documents_api.py` (10): details, download headers, HTML as attachment, expired link,
  deleted user, wrong secret, S3 presigning (moto), delete side effects, file-removal failure,
  delete during indexing.
- `test_quotas.py` (10): window alignment, limit and reset, first-denial order, cleanup,
  concurrency, 429 + `Retry-After` per user and global, anonymous requests don't count, 64 KB
  body limit.

**Questions to be able to answer:**
- Why does the upsert count correctly when two requests arrive at the same moment?
- Why is the per-user quota checked before the global one?
- How does the download route know the organization without a token, and why is that safe?
- Why is uploaded HTML never shown inline?
- A member gets 403 on `DELETE` for another tenant's document. Why doesn't that leak anything?
- What would happen to a route added without a `ROUTES` entry?

---

## M6: Full corpus and benchmark

### Pipeline

```
evaluation/reproduce.py                    (one command, separate atlas_bench DB + storage)
  1 drop/create atlas_bench, wipe data/bench_storage
  2 alembic upgrade head
  3 scripts.seed_demo
  4 scripts.import_datasets ibm --sample all ; wix --sample bench   (pinned revisions, seed 13)
  5 backend.workers.ingest --until-empty
  6 evaluation.benchmark --split test (and --split tuning)
       for each workspace: load questions → gold coverage check (stop if any gold doc missing)
       for each method: 1 untimed warm-up → each question: retrieve(depth 40) → chunks → documents
                         → Recall@5/@10, MRR@10, nDCG@10 → per-query rows
       summarize: means + bootstrap 95% intervals, P50/P95 latency → evaluation/results/<run>/
```

Every step after the database setup runs as `python -m ...` with only `POSTGRES_DB` and
`LOCAL_STORAGE_ROOT` changed, so the benchmark exercises the same code as normal operation.

### `scripts/import_datasets.py` (M6 additions)
- `clean_title()`: some IBM rows have the literal title `{{ document.title.text }}`; it falls
  back to the document's first Markdown heading.
- `select_wix_questions(seed, corpus_ids)`: from the 200 expert-written questions whose gold
  articles exist, `random.Random(13).sample(..., 50)`; the first 20 become `dev`, the rest `test`.
  Each entry stores the dataset row, the question's SHA-256 and the gold article IDs, written to
  `evaluation/manifests/wix_questions.json`.
- `load_wix(sample="bench")`: the gold articles of those 50 questions plus seeded distractors
  up to 500 articles.

### `evaluation/questions.py`
One `Question` type for both datasets: `id`, `split`, `text`, `gold_ids`, `reference_answer`.
IBM comes straight from the dataset's splits; Wix from the manifest, with the hash check.
`TUNING_SPLITS` (`train`, `dev`) and `TEST_SPLITS` (`test`) are the only split names the scripts
use, so the calibration script physically can't ask for test questions.

### `evaluation/metrics.py` (yours to review)

```python
def doc_ranking(chunk_doc_ids):                       # (1)
    return list(dict.fromkeys(chunk_doc_ids))

def recall_at(ranked_docs, gold, k):                  # (2)
    return len(set(ranked_docs[:k]) & set(gold)) / len(set(gold))

def mrr_at(ranked_docs, gold, k=10):                  # (3)
    for rank, doc in enumerate(ranked_docs[:k], start=1):
        if doc in gold:
            return 1 / rank
    return 0.0

def ndcg_at(ranked_docs, gold, k=10):                 # (4)
    dcg = sum(1 / math.log2(rank + 1)
              for rank, doc in enumerate(ranked_docs[:k], start=1) if doc in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(set(gold)), k) + 1))
    return dcg / ideal
```

1. The search ranks **chunks**; gold answers are **documents**. `dict.fromkeys` keeps the first
   occurrence of each document, i.e. each document gets the rank of its best chunk, and a
   document with 3 matching chunks can't take 3 places.
2. The fraction of gold documents found in the first k. Empty gold raises an error instead of
   returning a free 0 or 1.
3. Reciprocal rank of the **first** gold document; nothing in the top k gives 0.
4. Binary relevance: each gold document at rank r adds `1/log2(r + 1)` (rank 1 adds 1, rank 3
   adds 0.5). `ideal` is the best possible score, all gold documents at the top (capped at k),
   so a perfect ranking scores exactly 1.0 whatever the number of gold documents.

`percentile` is nearest-rank: P95 of 30 values is the 29th smallest (`ceil(0.95 × 30)`).
`bootstrap_ci` resamples the 30 questions with replacement 2,000 times (seeded), takes each
resample's mean, and reports the 2.5th and 97.5th percentiles of those means. It answers "how
much would this average move with a different 30 questions of the same kind".

**Complexity:** O(k) per question for each metric; the bootstrap is O(resamples × n).

### `evaluation/benchmark.py`
- `missing_gold()` → `indexed_source_ids()` (tenant-scoped: documents of *this* workspace that
  have chunks). Any missing gold document stops the run, because it would lower every method's
  score and look like a retrieval failure.
- `run_question()`: `retrieve(top_k=40)` (every candidate), map each chunk to its `source_id`,
  `doc_ranking`, score, and record the first gold rank, the top 10 documents and the measured
  timings.
- `summarize()` → `MethodSummary` per (dataset, split, method). `write_outputs()` writes
  per-query JSONL/CSV, `summary.json/.md`, and `config.json` (model revision, chunking, k, depth,
  git commit and whether the tree was dirty), `corpus.json` (document and chunk counts plus a
  SHA-256 fingerprint of all (source ID, content hash) pairs), `machine.json`.

### `scripts/calibrate_evidence.py` (updated)
Now per workspace: IBM `train` in `ibm-demo`, Wix `dev` in `wix-demo`, plus the same 20
off-topic questions in each. Run it against any database with `POSTGRES_DB=...`.

### `evaluation/answers.py`: answer quality (M6b)
- `pick_questions()`: 10 IBM + 10 Wix **test** questions by seed.
- `answer_with_documents()`: the real query graph (`run_query`, hybrid, top 5), so the evidence
  check, the prompt-injection defence and citation validation all apply; it keeps the cited
  chunks' text for grading.
- `answer_alone()`: the same chat model with `BASELINE_PROMPT` (question only, no sources).
- `run()`: both conditions per question, waiting so model calls are ≥ `--spacing` s apart; a
  failed call becomes an `error` record instead of stopping the run.
- `write_outputs()`: everything as JSONL, a shuffled `grading_sheet.csv` without the condition, a
  separate `grading_key.csv`, and `summary.json` (tokens, cost estimate from the verified prices,
  P50/P95 of rag end-to-end time).
- `write_grading_page()` → `grading.html` (template `evaluation/grading_page.html`): the sheet's
  rows as cards with passages joined in by item, never the condition. The data is embedded as
  JSON with every `<` escaped, rendered with `textContent` only (links only for `http(s)` URLs),
  and a strict Content-Security-Policy blocks all network requests. Grades autosave in the
  browser; **Download graded CSV** writes the sheet's exact columns.
- `grade_report(run, sheet)`: joins the graded CSV with the key and counts grades (including
  locked `error` rows) per condition and dataset; refuses to run while any row is ungraded.

### `backend/ingestion/registration.py` (fix)
Unchanged content still gets an updated title and source URL (no job), so metadata fixes like
the IBM title reach documents that were already indexed.

### Tests (16 new, 264 in total)
- `test_metrics.py` (8): hand-computed values for every metric, including nDCG = 0.9197 for gold
  at ranks 1 and 3, the k cap, empty-gold errors, nearest-rank percentiles, a reproducible
  bootstrap.
- `test_benchmark.py` (3): the coverage check (missing, registered-but-unindexed, another
  workspace's), chunk-to-document scoring with an exact expected ranking, summaries.
- `test_answers_eval.py` (4, fake model): both conditions, call spacing, abstention without a
  call, no sources in the baseline prompt, recorded failures, a blind sheet, the grade report,
  and a grading page that stays blind, can't be broken by `</script>` in an answer and locks
  error rows.
- `test_worker.py` (+1): a corrected title is applied on re-import without re-indexing.

**Questions to be able to answer:**
- Why collapse chunks to documents before scoring, and what goes wrong if you don't?
- Why does nDCG divide by the ideal DCG?
- What does the interval [0.75, 0.96] around an MRR of 0.861 tell you, and what doesn't it?
- Why does Wix keyword search score 0, and why does that make hybrid ≈ semantic there?
- Which questions were used to choose 0.65, and which were never looked at?

## M7: Frontend

What changed: two read-only endpoints, a React app in `frontend/`, and Caddy in Compose.

### Backend: `GET /workspace` and `GET /benchmark`

- `backend/services/workspace.py`
  - `get_organization(db, tenant)`: the caller's own organization row, filtered by
    `tenant.organization_id` like every other service.
  - `workspace_overview(db, tenant)`: three tenant-filtered queries.
    1. Document count per status (`GROUP BY status`).
    2. Chunk count.
    3. Dataset snapshots: `GROUP BY` the `dataset`, `revision` and `license` keys of the JSONB
       `source_metadata`, with `MIN`/`MAX` of `imported_at`. The ISO strings were written in one
       format, so text order is time order. Uploads have no `dataset` key and are left out.
  - Cost: one index-backed scan of the tenant's documents and one of its chunks. Fine at about
    5k chunks.
- `backend/services/benchmark.py`: `load_benchmark(root, dataset)`.
  - Picks the newest `benchmark-test-*` folder. The UTC timestamp in the name sorts as text, and
    `benchmark-tuning-*` folders are never used.
  - Keeps only that dataset's rows from `summary.json`.
  - Adds `config.json` (run time, git commit and dirty flag) and `corpus.json` (document and chunk
    counts).
  - Any missing key or wrong type returns `None`, which the API reports as `available: false`.
    It never falls back to a default number.
- `backend/api/workspace.py`: both routes take `CurrentTenant`. The benchmark route maps the
  caller's organization slug to a dataset with `settings.benchmark_datasets`, so a Wix user can
  only see Wix rows.
- Tests:
  - `tests/test_workspace_api.py`: the other tenant's documents and chunks aren't counted; the
    newest test run is chosen over an older one and a tuning one; only the caller's dataset is
    returned; an empty folder, an unmapped workspace and a malformed summary all give
    `available: false`.
  - `tests/test_route_matrix.py`: the two routes are added, so every token, role and
    cross-tenant check also runs against them.

### Frontend (`frontend/src`)

- `api.ts`: the one place that calls the backend.
  - It always uses the `/api` prefix, adds the bearer token, and never sends an organization.
  - It turns 401, 403, 404, 413, 415, 429 (with `Retry-After`) and 503 ("no Gemini key") into
    plain-language messages.
  - A 401 with a token signs the user out.
  - `browserUrl` adds the `/api` prefix to local signed links.
- `session.ts`: token, user and expiry in `sessionStorage`. Expired sessions are dropped on load.
- `App.tsx`: login gate, then the header, the current page and the disclaimer. It loads
  `/workspace` once after login and again after an upload or delete.
- `pages/Search.tsx`:
  - Sends one `POST /search` per question.
  - `components/AnswerText.tsx` splits the answer on `[S<n>]`. A label becomes a button only if it
    is in `citations`, i.e. the backend validated it. Clicking it scrolls to the cited
    `PassageCard` and highlights it.
  - An abstention shows a plain reason (`ABSTAIN_REASONS` in `format.ts`) plus the backend's
    evidence text.
- `pages/Playground.tsx`:
  - Sends three `POST /retrieve` calls (keyword, semantic, hybrid) with `Promise.allSettled`, so
    one failing method doesn't hide the other two.
  - Each column shows the server-measured `total_ms`, plus `embed_ms` when the method embedded
    the query. Hybrid rows also show their keyword and semantic ranks.
  - `components/BenchmarkTable.tsx` renders `/benchmark` as returned: mean, the [low, high]
    interval, P50/P95, and the number of questions. The text explains that overlapping intervals
    are not a difference, and that the latency was measured on the laptop.
- `pages/Documents.tsx`:
  - A list paged 50 at a time, a detail panel (chunks, latest job, provenance, link to the stored
    original, public source page), and an "open by ID" box. Another workspace's ID shows
    "Not found in your workspace." because the API answers 404.
  - Admins also get an upload form, which takes the accepted types and size from `/workspace`
    and polls `/jobs/{id}` every 2 s until the job succeeds or fails, and a delete button with a
    confirm step.
  - Members never see upload or delete, and the API refuses them with 403 anyway.
- `components/Disclaimer.tsx`: always visible. It says the workspaces are simulated and
  independently assembled, lists each dataset snapshot (revision, license, import dates), and
  says answers come from Gemini.
- `noHardcodedNumbers.test.ts`: loads every UI source file as raw text (Vite `import.meta.glob`)
  and fails on decimal literals or numbers followed by a unit. Tailwind class names like `px-1.5`
  are excluded.

### Caddy (`infra/Caddyfile`)

`handle_path /api/*` strips the prefix and proxies to `api:8000`. Every other path serves
`frontend/dist`, falling back to `index.html`, with a strict CSP and anti-framing headers. HTTPS is
turned off locally (`auto_https off`). M8 swaps `:80` for the domain.

## M8: Release

### Public demo access (ADR-025)

1. `pages/Login.tsx` calls `GET /auth/demo` when it opens. If the list isn't empty it shows one
   button per workspace and the daily search limit, both from the response. If the call fails or
   the list is empty, only the normal form is shown.
2. A button sends `POST /auth/demo {workspace}` (`backend/api/auth.py`, `demo_login`). The
   workspace must be in `settings.demo_workspaces`; the query then takes that organization's user
   with `role = 'member'`. The reply is the same as for a password login, so nothing after this
   point knows about demos except the quotas.
3. `backend/api/quotas.py`:
   - `client_ip` returns the caller's address (IPv6: its /64). Caddy sets it, uvicorn reads it.
   - `login_quota` runs before the password check on both login routes, key `login:ip:<ip>`.
   - `search_quota` and `retrieve_quota` use `search:ip:<ip>` and `retrieve:ip:<ip>` instead of
     the user ID when demo access is on and the caller isn't an admin. The key has no workspace in
     it, so switching workspace doesn't reset it.
4. `api.ts` shows long waits as minutes or hours (`wait` in `format.ts`).

Cost per request: one more counter statement on login, none on search or retrieve. No migration:
the counters use the existing `usage_counters` table.

Tests: `tests/test_demo_access.py`, plus both routes in `tests/test_route_matrix.py`.
