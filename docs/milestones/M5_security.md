# Milestone 5: Security and reliability verification

**Status:** implemented on branch `m5-security`, 18 Dec 2026. Not committed yet.
**Scope:** the endpoints the security matrix needs (`GET /documents/{id}`,
`GET /documents/{id}/source`, the signed download `GET /documents/{id}/source/file`,
`DELETE /documents/{id}`), per-user and global quotas (migration 0002), request size limits, a
database statement timeout, and the route-matrix tests. No new dependencies, no AWS, no Gemini
calls (tests use the fake model; the live checks never called `/search`).

How the code works: [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m5-security-and-reliability).

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | Zero leakage across all paths; test matrix in the report | Matrix below. `tests/test_route_matrix.py` (34 tests): bad credentials → 401 on every protected route; owner succeeds; other tenant's member and admin and a guessed ID → 404 on every ID route; a member's 403 on admin routes is identical for any ID; signed links fail on any tampering; tenant A's canary never appears in tenant B's list, retrieve or search results, nor in any prompt, in all 3 modes. Plus M1–M4 isolation, prompt-injection and upload tests, all still passing |
| 2 | A test enumerates all routes and fails if one has no authorization test | `test_every_route_is_in_the_matrix` compares the routes FastAPI really serves (`fastapi.routing.iter_route_contexts`, the same walk its OpenAPI generator uses) with the matrix. Mutation: adding an unlisted `GET /debug/env` makes it fail |
| 3 | Data survives a restart | Live, below: identical row counts and the same `/retrieve` result before and after `docker compose restart`; the quota counter survived too |
| — | Lint, types, tests | ruff "All checks passed!", mypy "Success: no issues found in 88 source files", pytest "248 passed, 1 deselected" (194 before M5 + 54 new; the deselected one is the Gemini cloud test) |

### Access matrix (what the tests assert)

"Bad token" = no token, garbage, expired, signed with another secret, wrong audience (each one
tested separately). "Other tenant" uses tenant A's resource ID with tenant B's credentials.

| Route | Anonymous / bad token | Member (own) | Admin (own) | Other tenant: member | Other tenant: admin | Guessed ID |
|---|---|---|---|---|---|---|
| `GET /health` | 200 (public) | 200 | 200 | — | — | — |
| `POST /auth/login` | public; wrong credentials → 401, identical for unknown emails (M1) | — | — | — | — | — |
| `GET /documents` | 401 | 200, own only | 200, own only | sees only own documents | sees only own documents | — |
| `POST /documents` | 401 | **403** | 202 | org comes from the token only (M2) | same | — |
| `GET /documents/{id}` | 401 | 200 | 200 | **404** | **404** | **404** |
| `GET /documents/{id}/source` | 401 | 200 (link) | 200 (link) | **404** | **404** | **404** |
| `GET /documents/{id}/source/file` | no token needed; missing/wrong/expired/tampered signature → 404 (422 if a field is missing) | 200 with a valid link | 200 with a valid link | B's valid link with A's ID → **404** | same | **404** |
| `DELETE /documents/{id}` | 401 | **403 for any ID** | 204 | **403**, same as for any ID | **404** | **404** |
| `GET /jobs/{id}` | 401 | 200 | 200 | **404** | **404** | **404** |
| `POST /retrieve` (3 modes) | 401 | 200 | 200 | A's canary never returned to B | same | — |
| `POST /search` (3 modes) | 401 | 200 | 200 | A's canary never in B's sources, answer, citations or prompt | same | — |

Also in the matrix tests: the owner's resource is still there after every attempted
cross-tenant delete, and anonymous requests never contain a canary. Earlier milestones cover
prompt injection (M4), oversized/unsupported uploads (M2: 413/415), forged and expired JWTs
(M1), duplicate ingestion, failed embedding and lease recovery (M2). All still pass.

**Mutation checks** (each change made tests fail, then was reverted): unlisted new route (1
failure), `get_document` without the tenant filter (2), `delete_document` without the tenant
filter (1), signature not checked (2), signed-link user not re-checked (1), HTML served inline
(1), quota never denies (5), `/search` without its quota (2).

### Persistence across restart (live, Compose stack on this laptop)

Inside the api container (token never printed; `/search` deliberately not called, as it would be
a real Gemini call):

```
--- BEFORE restart
alembic: 0002 | rows: {'organizations': 2, 'users': 4, 'documents': 50, 'chunks': 388, 'ingestion_jobs': 150, 'usage_counters': 0}
retrieve: 200 | top: Importing space and project assets into deployment spaces
--- docker compose restart
--- AFTER restart
alembic: 0002 | rows: {'organizations': 2, 'users': 4, 'documents': 50, 'chunks': 388, 'ingestion_jobs': 150, 'usage_counters': 1}
retrieve: 200 | top: Importing space and project assets into deployment spaces
```

The one `usage_counters` row was created by the pre-restart `/retrieve` call and was still there
afterwards: quotas don't reset on restart. (The rebuild just before also recreated the `db`
container; data lives in the named volume.)

## Problems found during M5

1. **FastAPI 0.168 hides included routes from `app.routes`** (they sit inside
   `_IncludedRouter` objects): a naive route enumeration found **0** API routes and would have
   passed vacuously. The test uses `iter_route_contexts`, which finds all 11.
2. **Role check vs "404, not 403":** a member calling `DELETE` on another tenant's document gets
   403, because the admin check runs first. The first version of the test flagged it. It doesn't
   leak anything (the 403 is identical for any ID); recorded in ADR-021 and now tested.
3. **Test isolation:** the test cleanup truncated `organizations` only, so the global search
   counter would have grown across tests; `usage_counters` is now truncated too.
4. **Uploaded HTML could have run on the app's origin** if served inline; it is now always an
   attachment, with `Content-Security-Policy: sandbox` on every download.
5. **Typing:** Starlette's test client returns `httpx2` responses (a renamed fork), so the matrix
   helper uses a small protocol type instead of importing either package.

## Known limitations

- Quota windows are fixed (UTC-aligned): up to 2x the limit across a window boundary.
  Requests with an invalid body still count.
- The 64 KB body limit relies on `Content-Length`; chunked bodies are bounded later by Caddy (M8).
- No per-request timeout inside the API yet (statement timeout and Gemini timeout only);
  Caddy's timeouts come in M8.
- A signed local link stays valid until it expires (max 5 minutes) even if the document's
  access would change, except that deleting the user or the document stops it.
- Database row-level security (RLS) is not used; isolation is enforced in every query and by
  composite foreign keys (MVP_PLAN lists RLS as optional).
- `POST /auth/login` has no brute-force limit yet; Argon2 makes each guess slow. Login throttling
  is a candidate for M8.

## Ownership task

I read the access matrix and the quota SQL (`backend/services/quotas.py`) with the walkthrough, and
record the review in `docs/DECISIONS.md`.
