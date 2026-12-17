# Milestone 1: Foundation (repo, stack, schema, auth)

**Status:** implemented on branch `m1-foundation`, 17 Dec 2026. All acceptance criteria verified.
**Scope:** git repo, uv project, Docker Compose (db + migrate + api), Alembic schema with
tenant-safe composite foreign keys, Argon2id + JWT login, TenantContext, `GET /health`,
`POST /auth/login`, `GET /documents`, demo seed, tests. No AWS, no Gemini, no model download.

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | `docker compose up` brings up db + api; `/health` reports DB and pgvector | db healthy, migrate exited 0, api running; `{"status":"ok","database":"ok","pgvector":"1.0.0"}` HTTP 200 |
| 2 | Migration upgrade → downgrade → upgrade | `test_upgrade_downgrade_upgrade` passed; `test_models_match_migration` confirms models and hand-written migration describe the same schema |
| 3 | Login gives a JWT; wrong password / expired / forged token → 401 | 14 tests in `test_auth.py`; live against the container: login 200, no token 401, tampered token 401, wrong password 401 |
| 4 | Tenant A never sees tenant B's rows | 2 API tests. Mutation check: with the tenant filter removed both failed; restored, both pass |
| 5 | DB rejects a chunk whose organization differs from its document's | `test_chunk_cannot_reference_another_tenants_document` (and the same for jobs) |
| 6 | ruff, mypy, pytest pass | ruff "All checks passed!", mypy "no issues found in 31 source files", pytest "26 passed, 1 warning" |

Also verified: the seed script is idempotent (second run creates nothing new), and data survives a
container restart (`4 users after restart`).

### Problems found and fixed during M1
- **`.env` is protected by a local hook**, so Claude can neither write nor read it. Added
  `scripts/init_env.py`, which the user runs once.
- **Seed bug:** the seed script read passwords from the process environment, but `.env` is not
  loaded there. It now loads `.env` through pydantic-settings, like the app.
- **Ruff edited `docs/MVP_PLAN.md`** (one blank line in a code example). Reverted, and `docs/` is
  excluded from ruff.

---

## How a request flows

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

---

## Code walkthrough

### 1. `pyproject.toml`: project setup
One uv project at the repo root covers `backend/`, `scripts/` and `tests/`, so they share one
environment.
- `requires-python = ">=3.12,<3.13"`: some packages used later (onnxruntime, PyMuPDF) don't
  support 3.14 yet (ADR-010).
- Dependencies are listed without versions; `uv.lock` pins the exact versions. Installed:
  FastAPI 0.168, SQLAlchemy 2.1, psycopg 3.3, Alembic 1.20, PyJWT 2.15, argon2-cffi 25.1.
- Ruff rules include `S` (Bandit security checks: hard-coded passwords, `assert` in production
  code). Tests are exempt from those two.
- mypy runs in `strict` mode: every function needs type annotations.

### 2. `backend/config.py`: settings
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

### 3. `backend/database/session.py`: connections
- `get_engine()` is cached: one connection pool per process. `pool_pre_ping=True` tests a pooled
  connection before use, which is why the API recovered after a database restart.
- `get_db()` is a FastAPI dependency that **yields** one session per request; the `with` block
  closes it even when the request fails.
- Synchronous by design (ADR-004).

### 4. `backend/database/models.py`: the schema (core of tenant isolation)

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

### 5. Migrations: `migrations/env.py`, `versions/0001_initial_schema.py`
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

### 6. `backend/auth/security.py`: passwords and tokens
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

### 7. `backend/auth/deps.py`: where the tenant is decided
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

### 8. `backend/services/documents.py`: tenant-scoped queries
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

### 9. API: `schemas.py`, `health.py`, `auth.py`, `documents.py`, `main.py`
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

### 10. Scripts
- **`seed_demo.py`**: creates `ibm-demo` and `wix-demo`, each with `admin@...atlas.local` and
  `member@...atlas.local`. Idempotent (looks up by slug/email, then creates or updates).
  Passwords come from `.env` (pydantic-settings, 12-character minimum). `seed()` takes the session
  as an argument so tests can call it directly.
- **`init_env.py`**: generates the secrets. Creates the file with `O_CREAT | O_EXCL, 0o600`, so it
  can never overwrite an existing `.env` and is owner-only from the moment it exists. Prints only
  variable names.

### 11. Infrastructure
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

### 12. Tests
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

## Known limitations
- **Test deprecation warning:** Starlette suggests replacing `httpx` with `httpx2` in its test
  client. Switching is a dependency change and needs approval; harmless for now.
- **No login rate limiting yet** (quotas and rate limits are M5).
- The `pgvector/pgvector:pg17` image tag is not pinned to an exact version (currently pgvector
  1.0.0). Pin it before the M8 deploy.
- SQLAlchemy resolved to 2.1 rather than the 2.0 named in CLAUDE.md (same 2.x API).
- `/health` is public and shows the pgvector version: a small, accepted information leak.

## Ownership task (from the reference plan)
Review the tenant-filtered SQL yourself: `backend/services/documents.py` and the composite foreign
keys in `backend/database/models.py`. Record the review in `docs/DECISIONS.md`.
