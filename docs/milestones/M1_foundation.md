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
- **`.env` is protected by a local hook**, so the coding assistant can neither write nor read it.
  Added `scripts/init_env.py`, which I run once by hand.
- **Seed bug:** the seed script read passwords from the process environment, but `.env` is not
  loaded there. It now loads `.env` through pydantic-settings, like the app.
- **Ruff edited `docs/MVP_PLAN.md`** (one blank line in a code example). Reverted, and `docs/` is
  excluded from ruff.

---

## Walkthrough

Moved to [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m1-foundation), which keeps the
explanations of every milestone in one place. This file keeps the evidence.

## Known limitations
- **Test deprecation warning:** Starlette suggests replacing `httpx` with `httpx2` in its test
  client. Switching is a dependency change and needs approval; harmless for now.
- **No login rate limiting yet** (quotas and rate limits are M5).
- The `pgvector/pgvector:pg17` image tag is not pinned to an exact version (currently pgvector
  1.0.0). Pin it before the M8 deploy.
- SQLAlchemy resolved to 2.1 rather than the 2.0 named in CLAUDE.md (same 2.x API).
- `/health` is public and shows the pgvector version: a small, accepted information leak.

## Ownership task (from the reference plan)
I review the tenant-filtered SQL myself: `backend/services/documents.py` and the composite foreign
keys in `backend/database/models.py`. Record the review in `docs/DECISIONS.md`.
