# Milestone 3: Retrieval (keyword, semantic, hybrid) + `POST /retrieve`

**Status:** implemented on branch `m3-retrieval`, 18 Dec 2026. Not committed yet.
**Scope:** `backend/retrieval/{hits,keyword,semantic,rrf,service}.py`, `POST /retrieve` (no LLM),
tests. No new dependencies, no migration (the FTS columns, GIN indexes and vector column exist
since M1), no AWS, no Gemini.

How the code works: [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m3-retrieval).

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | RRF unit tests: missing entries contribute 0, deterministic ties, dedup, hand-computed scores | `tests/test_rrf.py`, 8 tests: hand-computed `1/62 + 1/61` etc. (rel 1e-12), a chunk missing from a list gets no term, equal scores ordered by chunk ID in any input order (2 and 3 lists), duplicate in one list counted once at its best rank, chunk in both lists appears once. Mutations caught: removing the ID tie-break, and keeping the last instead of the first rank |
| 2 | Exact identifier found by keyword; paraphrase found by semantic | `tests/test_retrieval_quality.py` with the **real** bge-small model: `WML_DEPLOY_4021` → keyword returns exactly that chunk; a paraphrase sharing no content words → keyword returns nothing, semantic and hybrid rank the right chunk first. Also on the live IBM corpus (below) |
| 3 | Every mode is tenant-filtered (canary per mode) | Service: `test_every_mode_is_tenant_filtered[keyword/semantic/hybrid]`: the canary is tenant A's top hit (positive control) and never appears for tenant B, although it is the best match. API: `test_other_tenant_never_sees_the_canary[...]` and `test_organization_cannot_be_chosen_in_the_body` (422). Mutations caught: removing `organization_id` from the keyword SQL fails the keyword and hybrid canary tests; same for the semantic SQL |
| 4 | Timings are measured, not constant | `test_timings_are_measured`: an embedder that sleeps 80 ms shows `embed_ms ≥ 80`, a fast one `< 80`; every stage > 0; `total_ms ≥` the sum of the stages. Stages that didn't run are `null`. Live numbers below differ per query |
| — | Lint, types, tests | ruff "All checks passed!", mypy "Success: no issues found in 68 source files", pytest "145 passed" (96 before M3 + 49 new) |

## Live check on the indexed IBM corpus (388 chunks, Compose stack, this laptop)

Run inside the api container against the running server as the `ibm-demo` member (the token was
created in-process and never printed). Top 3, single runs, so these are observations, not
P50/P95:

| Query | Method | Top result | Timings (ms) |
|---|---|---|---|
| `max_phrase_len` | keyword | "Classifying text with a custom classification model" | keyword 12.3, total 12.4 |
| `max_phrase_len` | semantic | same document first (first semantic query: model load) | embed **761.0**, semantic 18.7, total 781.2 |
| "how do I move things from a project into the place where models are served" | keyword | no results (FTS needs every term) | keyword 6.0 |
| same | semantic | "Importing space and project assets into deployment spaces" (ranks 1 and 2) | embed 22.4, semantic 11.1, total 34.0 |
| same | hybrid | same, `kw=None sem=1` | embed 20.4, keyword 3.0, semantic 9.1, fusion 0.2, total 33.2 |
| "connect to cloud object storage" | hybrid | "IBM Cloud Object Storage (infrastructure) connection", `kw=1 sem=2`, overtaking `kw=3 sem=1` | embed 16.2, keyword 11.2, semantic 10.5, fusion 0.4, total 38.9 |

**API memory** (`docker stats`): 120.7 MiB after start, **314.4 MiB** after the first semantic
query loaded the model (about +194 MiB). The worker was idle at 153.5 MiB (it peaks at
~480–530 MB while embedding, see M2). P50/P95 latency at full corpus size: **not measured yet**
(M6 benchmark).

## Problems found and fixed during M3

1. **Single-dash CLI flags became exclusions.** `websearch_to_tsquery` reads a leading `-` as NOT:
   `-verbose` → `!'verbose'`, `cpdctl -v` → `'cpdctl' & !'v'`. Leading dashes are now dropped
   before the query reaches Postgres. My first test used `--all`, which Postgres turns into
   `!!'all'` (double negation, right by accident), so it passed even without the fix. The
   mutation check exposed that; the test now uses `-verbose` and fails without the fix.
2. **English stopwords as identifiers.** `fts_english` drops words like `all` and `is`; the
   `simple` column keeps them, so `--all` finds `cpdctl export --all` (tested; removing the
   `simple` match fails the test).
3. **Silent query truncation.** fastembed truncates input at 512 tokens. Semantic and hybrid
   queries are now counted with the bge tokenizer (prefix included) and rejected with 422 above
   510 tokens. A 1,000-character query can be 1,008 tokens, so the 1,000-character schema limit
   alone was not enough.
4. **Test assumptions corrected (not code bugs):** a hand-computed RRF score can differ from the
   exactly rounded fraction by one unit in the last place, because each `1/(k+rank)` term is a
   rounded float; the test compares at `rel=1e-12`. The first API canary test flagged
   "CANARY" in tenant B's response, but that was B's *own query*, echoed back; the results were
   empty. The test now checks the results.

## Known limitations

- **FTS needs every query term** (`websearch_to_tsquery` ANDs them). Long natural-language
  questions often match nothing by keyword, which makes hybrid equal to semantic for them. Its
  effect on recall is measured in the M6 benchmark, not guessed here.
- Hybrid runs keyword and semantic **one after the other**; M4's LangGraph runs them in parallel
  with separate sessions.
- Results are per chunk: two chunks of the same document can take two of the top 5 (seen live).
  No document-level diversity in v0.1.
- Exact vector search is a linear scan over the tenant's chunks (fine at ~10–20k, ADR-006).
- The api process now holds its own copy of the model (~194 MiB), next to the worker's while it
  indexes (ADR-016).
- Data: 1 of the 50 IBM documents has the literal title `{{ document.title.text }}` in the
  dataset (source `807D82C6…`, "membership-inference-attack"). It shows up as such in results.
  To fix during the full import in M6 (e.g. fall back to the first heading).
- Excerpts are the first 400 characters of the chunk, not the passage that matched.

## Ownership task

`rrf.py` and the tenant SQL in `keyword.py` and `semantic.py` are mine to own. I walk through them with the
line-by-line notes in [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m3-retrieval), then record
the review in `docs/DECISIONS.md` (as for M2's job queue).
