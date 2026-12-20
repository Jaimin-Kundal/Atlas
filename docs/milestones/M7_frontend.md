# Milestone 7: Frontend

**Status:** branch `m7-frontend`, 20 Dec 2026; not committed yet. Built, tested, and walked
through in the browser by you (criterion 2).
**Scope:** React + Vite + TypeScript + Tailwind app (`frontend/`), `GET /workspace` and
`GET /benchmark`, Caddy in Compose. Gemini was called only from your browser during the walk-through (one call per question).

How the code works: [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m7-frontend). Decisions: ADR-023.

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | `npm run build`, `npm run lint`, `npm test` pass | build: "✓ built" (JS 245.6 kB, 76.4 kB gzip; CSS 17.5 kB); lint: no output (0 problems); test: "Test Files 6 passed (6), Tests 18 passed (18)" |
| 2 | Two-minute demo works end to end locally against the real backend | Your browser walk-through (you reported all steps working), cross-checked in the API log since the last restart: 8 answered searches (`POST /search` 200, no generation errors from 07:24 UTC), 1 cross-tenant `GET /documents/{id}` → 404 and 11 own-document → 200, an admin upload (`POST /documents` 202) whose job ran to `succeeded` in 1 attempt (`sample.txt` → `indexed`, polled 2× by the UI). The log shows **no playground (`POST /retrieve`) requests** from the browser since the restart; the playground was checked through Caddy with the real stack instead (below). Non-LLM checks through Caddy below |
| 3 | No hard-coded or fake numbers in the UI | `noHardcodedNumbers.test.ts` scans every UI source file: no decimal literals, no numbers with units. Page tests render mocked responses and assert the shown values are exactly the mocked ones (timings, metrics, intervals, counts, tokens). Missing values render "not measured" |
| — | Python lint, types, tests | ruff "All checks passed!" (106 files formatted), mypy "Success: no issues found in 101 source files", pytest "274 passed, 1 deselected" (264 before M7 + 10 new: 6 in `test_workspace_api.py`, 4 access-matrix cases for the two new routes) |

### Checks through Caddy (real stack, 20 Dec 2026)

| Check | Result |
|---|---|
| `GET /` | 200 `text/html`, CSP `default-src 'self'; script-src 'self'; …; frame-ancestors 'none'`, `X-Frame-Options: DENY` |
| deep link `/some/deep/link` | 200 (falls back to the app) |
| `GET /api/health` | `{"status":"ok","database":"ok","pgvector":"1.0.0"}` |
| `GET /api/workspace` without a token | 401 |
| IBM member `GET /api/workspace` | `ibm-demo`, 1,144 indexed, 4,496 chunks, `ibm-research/watsonxDocsQA` at `f7da4b6d…`, apache-2.0, imported 17 to 18 Dec 2026 |
| IBM member `GET /api/benchmark` | run `benchmark-test-20261218T080345Z`; Recall@5 keyword 0.7333 / semantic 0.9667 / hybrid 1.0; P95 6.0 / 90.1 / 95.4 ms (same as M6) |
| Wix member `GET /api/benchmark` | 500 documents; Recall@5 keyword 0.0 / semantic 0.8833 / hybrid 0.8833 (same as M6) |
| Playground: `POST /api/retrieve` ×3, "How do I create a prompt template in Prompt Lab?" | keyword 26.1 ms, semantic 877.3 ms, hybrid 105.5 ms. The semantic call was the first query after an API restart (embedding model warming up), so it is not representative |
| Cross-tenant: an IBM document ID requested by the Wix member | `GET /documents/{id}` → 404 `{"detail":"document not found"}`; `GET /documents/{id}/source` → 404 (the IBM member gets 200) |

Tokens for these checks were signed locally with the app's own `create_access_token` for the
seeded member users. Neither the secret nor the tokens were printed.

## Problem found during the walk-through

The first four questions abstained with "The model couldn't be reached" (07:18–07:20 UTC). The API
log showed `ConnectError: Temporary failure in name resolution`: this machine's network briefly
couldn't resolve `generativelanguage.googleapis.com`. Ten connection checks from the container a
few minutes later all succeeded and every later question was answered. Not a code bug; the UI
did the right thing (abstained, said why). If it recurs, the containers can get fixed public DNS
servers in `compose.yaml` (not done).

## Bug found by the tests

Wrong credentials on the login page showed "Something went wrong" instead of "Email or password
is incorrect." (the message was wrapped in a plain `Error` that the notice didn't recognize).
`App.test.tsx` caught it; fixed in `Login.tsx`.

## Known limitations

- Documents can only be paged (50 at a time). There's no search or filter, and no total page
  count.
- The cross-tenant demo step works by opening another workspace's document ID by hand.
- Accessibility was checked by construction (labels, roles, keyboard focus, visible focus ring,
  contrast from the Tailwind slate/indigo scale). No formal audit and no screen-reader test.
- No end-to-end browser test (no browser on this machine). The browser walk-through is manual.
- Answer latency on the Search page is shown per request. It isn't aggregated anywhere.
