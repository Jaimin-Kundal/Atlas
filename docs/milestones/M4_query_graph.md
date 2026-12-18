# Milestone 4: LangGraph query graph, citations, abstention, `POST /search`

**Status:** implemented on branch `m4-query-graph`, 18 Dec 2026. All five criteria shown to
pass; criterion 5 (one real Gemini call) was run once, with your explicit approval.
**Scope:** `backend/rag/{state,graph,nodes,prompt,evidence,citations,llm}.py`, `POST /search`,
`scripts/calibrate_evidence.py`, tests. New dependencies (both named in CLAUDE.md's fixed
choices): `langgraph` 1.3.4, `langchain-google-genai` 4.6.0 (pulls `google-genai` 3.11.1).

How the code works: [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m4-query-graph-citations-abstention).

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | Graph tests for each route (keyword / semantic / hybrid / abstain) | `test_each_retrieval_route_answers_with_citations[KEYWORD/SEMANTIC/HYBRID]` streams the graph and asserts the exact node sequence: the search node(s), then `merge → evidence_check → generate → validate_citations`; for hybrid both searches run in the same step and `merge` runs **once** (fan-in). Abstain route: `test_no_results_abstains_without_calling_the_llm[...]` ends at `abstain`. `test_hybrid_branches_use_separate_sessions`: two distinct DB sessions |
| 2 | A made-up citation ID in model output is rejected | `test_citations.py` (12 bad-output cases: label never supplied, inline-only or list-only invented label, raw UUID instead of label, missing/empty citations, non-JSON, wrong schema) → safe abstention; through the graph: `test_invented_citation_from_the_model_is_rejected`; over HTTP: `test_invented_citation_is_never_shown` |
| 3 | Empty or low-evidence retrieval abstains **without** calling the LLM | `test_no_results_abstains_without_calling_the_llm[3 modes]` and `test_low_similarity_abstains_without_calling_the_llm`: `chat.calls == []`; over HTTP: `test_abstention_is_explicit_and_skips_the_model` (`model: null`, `usage: null`). Live dry run below: off-topic questions abstain with no model call |
| 4 | Injected instructions don't change the prompt structure (fake model) | `test_injected_text_stays_inside_its_source_block`: a chunk containing `</source>`, a fake `SYSTEM:` line, JSON and a forged `<source id="S9">` → same message roles, **identical** system message, exactly one `<source>` block per chunk, the attack text escaped (`&lt;/source&gt;`) inside its block. `test_model_obeying_an_injection_is_still_rejected`: a model that "obeys" and cites `S9` → `invalid_citation` |
| 5 | One opt-in real Gemini smoke test (`pytest -m cloud`), run only after approval | `uv run pytest -m cloud -s tests/test_gemini_smoke.py` → "1 passed, 1 warning in 2.88s". `model=gemini-3.5-flash-lite usage={'input_tokens': 240, 'output_tokens': 38, 'total_tokens': 278}`; `answer='To deploy a model, promote it from a project to a deployment space, then create an online deployment.' reason=None` (valid JSON, cites the supplied S1). Excluded from routine runs by the `cloud` marker |
| — | Lint, types, tests | ruff "All checks passed!", mypy "Success: no issues found in 81 source files", pytest "194 passed, 1 deselected" (145 before M4 + 49 new; the deselected one is the cloud test) |

**Mutation checks** (each change made at least one test fail, then was reverted): no HTML
escaping of source text (2 failures), evidence check ignored (4), no citation-label check (7),
inline `[Sx]` labels not checked (1), no tenant predicate in semantic SQL (2), keyword rule
always passing (4).

**Tenant isolation through the graph:** `test_other_tenants_chunks_never_reach_the_model[3 modes]`
inspects every prompt the fake model received: tenant B asking for tenant A's canary text gets
only its own chunk in the `<source>` blocks. Same over HTTP in
`test_other_tenant_canary_never_reaches_model_or_response`.

## Model choice (verified 18 Dec 2026 on Google's pricing, models and deprecations pages)

| Model ID | Paid price per 1M tokens (input / output) | Free tier | Shutdown |
|---|---|---|---|
| **`gemini-3.5-flash-lite` (chosen)** | $0.30 / $2.50 (output includes thinking tokens) | yes | none announced |
| `gemini-3.1-flash-lite` | $0.25 / $1.50 | yes | **7 May 2027**: inside the demo window, rejected |
| `gemini-2.5-flash-lite` | $0.10 / $0.40 (from a page summary, not verbatim) | yes | none announced, but access limited to past users |

Free-tier prompts and responses may be used by Google to improve its products ("Used to improve
our products: Yes" on the free tier, "No" on paid). Acceptable only because the corpus is public
(ADR-009). Settings: temperature 0, `thinking_level="minimal"` (the library notes this model
rejects `thinking_budget=0`), max 1,024 output tokens, 30 s timeout, 2 retries, JSON output with
a response schema. The smoke test confirmed the API accepts `thinking_level="minimal"` and
the JSON schema for this model. **It also showed that this model ignores `temperature`**
(library warning: "uses fixed sampling defaults; the sampling parameter(s) temperature will be
ignored"), so answers are not guaranteed to be identical between runs. Building the adapter with a dummy key made **0** network
connection attempts (socket-level check), so the routine tests can't reach Google.

**Cost:** the smoke test (2 short sources) used **240 input + 38 output tokens**: ≈ $0.00017 at
paid prices, $0 on the free tier. A real 5-source answer is larger: the live dry-run prompts were
6,810 and 7,863 characters, roughly 2,000 input tokens at ~4 characters per token (**estimated,
not measured**) ≈ $0.0006 input plus at most $0.0026 for the 1,024-token output cap.
Gemini latency on real questions: **not measured** (the 2.88 s test time includes start-up).

## Evidence threshold calibration (IBM **train** questions only)

`uv run --group data python -m scripts.calibrate_evidence` (hybrid, top 5, real bge-small,
`ibm-demo` smoke corpus; the 30 test questions are never loaded). Output:
`evaluation/results/evidence_calibration.json`. Run twice, identical results:

- 45 train questions: gold document in the hybrid top 5 for **45/45**; keyword match for 32/45;
  best cosine similarity min 0.590 / median 0.820 / max 0.923.
- 20 hand-written off-topic questions (synthetic, labelled as such): keyword match 0/20; best
  similarity min 0.385 / median 0.519 / max 0.595.

| Threshold | Train wrongly abstained | Off-topic abstained |
|---|---|---|
| 0.59 | 0/45 | 19/20 |
| 0.60 | 0/45 | 20/20 |
| **0.65 (chosen)** | **0/45** | **20/20** |
| 0.72 | 0/45 | 20/20 |
| 0.73 | 1/45 | 20/20 |

Zero errors on both sets from 0.60 to 0.72; 0.65 is the middle. **Provisional** (ADR-018).

## Live dry run (real corpus and embedder, FAKE chat model, nothing sent to Google)

Hybrid, top 5, `ibm-demo`, threshold 0.65, run on the host:

| Question | Evidence | Best similarity | Model called | Timings (ms) |
|---|---|---|---|---|
| "How do I move assets from a project into a deployment space?" | semantic_match | 0.850 | yes (5 sources, 6,810 chars) | keyword 12.4, embed 713.7 (model load), semantic 17.1, fusion 0.2, total 748.0 |
| "What is max_phrase_len used for?" | keyword_match | 0.687 | yes (7,863 chars) | keyword 6.6, embed 17.2, semantic 10.7, total 39.2 |
| "Who painted the Mona Lisa?" | low_similarity | 0.456 | **no** | total 35.1 |
| "What is the recommended pizza topping?" (not in the calibration set) | low_similarity | 0.484 | **no** | total 34.4 |

`generate_ms` in this run measures the fake model, so it says nothing about Gemini latency.
Gemini latency: **not measured**.

**Running stack without a key** (rebuilt Compose images, called inside the api container as the
`ibm-demo` member, token never printed):
`/search 503 {"detail":"answer generation is not configured"}` and
`/retrieve 200 top: Watson Machine Learning Python client samples and examples`.

## Problems found during M4

1. **Model availability changes fast.** `gemini-3.1-flash-lite`, the cheapest current option,
   shuts down on 7 May 2027, before the demo would end, so the choice is 3.5 Flash-Lite. The model
   name is a setting (`GEMINI_MODEL`), so switching needs no code change.
2. **Thinking can't be switched off with `thinking_budget=0`** on 3.5 Flash-Lite (per the
   library's source); the adapter uses `thinking_level="minimal"` instead. Output price includes
   thinking tokens, so this matters for cost. Unverified until the smoke test.
3. **The M3 service had to be split** so the graph could reuse it without copying:
   `check_query_length()` and `rank_results()` are now shared, and each ranked chunk carries its
   cosine `similarity` (needed by the evidence check even for hybrid, whose score is RRF). The 49
   M3 tests passed unchanged after the refactor.
4. **Temperature is ignored by 3.5 Flash-Lite** (found by the smoke test). The setting stays in
   config for models that honour it, but reproducibility can't rely on it here; the benchmark
   (M6) should record that answers may vary between runs.
5. **The smoke-test answer had no inline `[S1]`** in its text, only `"citations": ["S1"]`.
   Validation accepts either; the UI (M7) shows citations from the list, so it doesn't depend
   on inline markers.
6. **My own slip:** while restoring files after the mutation checks I copied `semantic.py` into
   `backend/rag/`. It was unused and byte-identical; removed before commit.

## Known limitations

- **The threshold is provisional:** 45 train questions on a 50-document corpus that was
  *built* to contain their gold documents, and an easy, synthetic off-topic set. Recalibrate on
  the full corpus in M6 (train only), and separately for Wix if its similarities differ.
- **In-domain but unanswerable questions pass the pre-filter** (they're similar to real docs);
  the model must abstain on them, and the M6 review checks that.
- **A valid citation is not proof of support.** Validation checks that labels were supplied,
  not that the source says what the answer claims (manual review in M6).
- **Provider failures become abstentions** (`generation_error`, logged with the exception type),
  so an outage looks like "no answer" in the UI; the reason field tells them apart.
- No per-user rate limit or quota yet (M8); free-tier rate limits are not handled beyond the
  client's 2 retries.
- One question, no conversation history (by design for v0.1).
- Context size is bounded by `top_k` ≤ 10 chunks of ≤ 510 bge tokens each, not by a Gemini
  token count.

## Ownership task

`backend/rag/evidence.py` (evidence policy) and `backend/rag/citations.py` (citation validation)
are yours. Walk through them with the notes in
[`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m4-query-graph-citations-abstention), check the
calibration table above, and record your review in `docs/DECISIONS.md`.
