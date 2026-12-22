# Milestone 6: Full corpus and benchmark

**Status:** branch `m6-benchmark`, 18 Dec 2026; not committed yet. M6a (retrieval benchmark,
local, no LLM): done. M6b (answer quality vs an LLM-only Gemini baseline): the approved run is
done and graded by hand, blind to the method label.
**Scope:** full IBM corpus + Wix bench subset, `evaluation/{questions,metrics,benchmark,
reproduce}.py`, threshold re-calibration on the full corpus, the full corpus in the dev database.
No new dependencies, no AWS. Gemini: only the one approved M6b run below (40 attempts).

How the code works: [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m6-full-corpus-and-benchmark).

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | Metric unit tests against hand-computed examples | `tests/test_metrics.py` (8): Recall, MRR (incl. a gold doc at rank 11 → 0), nDCG (gold at rank 3 → 0.5; gold at ranks 1 and 3 → 1.5 / (1 + 1/log2 3) = 0.91972), ideal capped at k, empty gold → error, nearest-rank percentiles, seeded bootstrap. `tests/test_benchmark.py` (3) checks chunk → document collapsing with an exact expected ranking (`["other", "gold"]`, MRR 0.5) |
| 2 | Gold-document coverage check passes before scoring | `missing_gold()` stops the run if any gold document isn't indexed in its workspace (tested: missing, registered-but-unindexed and another workspace's document are all reported). Live: "ibm/test: 30 questions, all gold documents indexed", "wix/test: 30 questions, all gold documents indexed" (and train/dev) |
| 3 | Final IBM numbers use only the 30 test questions; nothing tuned on them | The only tuning in M6 (evidence threshold) uses `TUNING_SPLITS` = IBM `train` + Wix `dev`; the calibration script has no way to request test questions. Test numbers below come from `--split test` (30 IBM test, 30 Wix test) |
| 4 | Results reproduce from a clean DB with one command | `uv run --group data python -m evaluation.reproduce --tuning`: drop/create `atlas_bench`, migrate, seed, import, index, benchmark. Run log: "reproduced in 18.8 min", exit code 0 (steps below) |
| — | Lint, types, tests | see the final check at the end of this file |

### Reproduction run (18 Dec 2026, this laptop: x86_64, 12 CPUs, 14.8 GiB, Python 3.12.14)

| Step | Result | Time |
|---|---|---|
| 1. recreate `atlas_bench` + storage | | 0.2 s |
| 2. migrate | | 0.2 s |
| 3. seed workspaces | | 1.7 s |
| 4a. import IBM all | 1,144 queued | 19.1 s |
| 4b. import Wix bench | 500 queued | 21.1 s |
| 5. index (one host worker) | 1,644 jobs `succeeded`, 0 failed, all attempt 1 | 1,031.2 s (≈ 96 docs/min) |
| 6. benchmark test splits | coverage check passed | 30.3 s |
| 6b. benchmark tuning splits | coverage check passed | 23.3 s |

Corpus: IBM 1,144 documents → 4,496 chunks (tokens min 5 / avg 272 / max 450, 0 over 510);
Wix 500 articles → 1,069 chunks (min 6 / avg 261 / max 450, 0 over 510). Fingerprints (SHA-256
of all source ID + content hash pairs): IBM `77084e14…`, Wix `b99dbb6b…`
(`evaluation/results/benchmark-test-20261218T080345Z/corpus.json`).

**Caveat:** this run used the M6 code before it was committed (`config.json` records commit
`b150037` with `"dirty": true`). Re-running the same command after the commit gives a
clean-commit record.

## Results: test splits (final numbers)

Document level, 30 questions each, mean [bootstrap 95% interval]; latency = measured retrieval
per query including query embedding, warm model, sequential, nearest-rank.

| Workspace | Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | P50 ms | P95 ms |
|---|---|---|---|---|---|---|---|
| IBM | keyword | 0.733 [0.57, 0.90] | 0.767 [0.60, 0.90] | 0.607 [0.44, 0.75] | 0.647 [0.48, 0.78] | 2.9 | 6.0 |
| IBM | semantic | 0.967 [0.90, 1.00] | 0.967 [0.90, 1.00] | 0.843 [0.73, 0.94] | 0.874 [0.78, 0.95] | 67.7 | 90.1 |
| IBM | hybrid | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.861 [0.75, 0.96] | 0.894 [0.81, 0.97] | 80.0 | 95.4 |
| Wix | keyword | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 2.4 | 3.9 |
| Wix | semantic | 0.883 [0.77, 0.97] | 0.917 [0.82, 0.98] | 0.819 [0.70, 0.92] | 0.806 [0.71, 0.89] | 46.3 | 63.9 |
| Wix | hybrid | 0.883 [0.77, 0.97] | 0.917 [0.82, 0.98] | 0.789 [0.66, 0.91] | 0.783 [0.68, 0.87] | 46.8 | 58.9 |

How to read it honestly:
- **IBM:** hybrid finds the gold document in the top 5 for all 30 test questions, semantic for
  29. The intervals of hybrid and semantic overlap heavily: with 30 questions this does **not**
  show hybrid is better than semantic. Both clearly beat keyword alone. The `[1.00, 1.00]`
  interval only means all 30 resamples were perfect, not that hybrid can't miss.
- **Wix:** keyword returns no documents at all for 27/30 test questions (and only non-gold ones
  for the other 3). Wix expert questions are long and conversational (median 18 words, up to 46),
  and FTS here requires every term in one chunk. So hybrid = semantic on Wix except for exactly
  those 3 questions, where keyword's non-gold hits pushed the gold document down (first gold
  rank 1 → 3, 4 → 5, 2 → 3); hence hybrid's slightly lower MRR.
- Tuning splits (IBM train, Wix dev; `benchmark-tuning-…`) show the same pattern: IBM hybrid and
  semantic Recall@5 0.889, keyword 0.600; Wix keyword 0.000.
- Latency is retrieval only on this laptop; EC2 t4g.small numbers: **not measured** (M8).
  End-to-end answer latency: **not measured** (M6b).

## Evidence threshold on the full corpus (tuning questions only)

`POSTGRES_DB=atlas_bench uv run --group data python -m scripts.calibrate_evidence` →
`evaluation/results/evidence_calibration_atlas_bench.json`:

| | IBM (train, 45) | Wix (dev, 20) |
|---|---|---|
| Keyword matches: tuning / off-topic | 36 / **2** | 2 / 0 |
| Gold document in hybrid top 5 | 40 | 17 |
| Tuning best similarity: min / median | 0.685 / 0.820 | 0.664 / 0.786 |
| Off-topic best similarity: median / max | 0.575 / 0.767 | 0.532 / 0.618 |
| Thresholds with 0 tuning questions wrongly abstained | ≤ 0.79 (all shown) | ≤ 0.66 |
| Off-topic abstained at 0.65 | 18/20 | 20/20 |

From 0.62 to 0.66 no tuning question is wrongly abstained in either workspace and every
off-topic question without a keyword match abstains. **0.65 is kept** (ADR-018, ADR-022), close
to Wix's edge (first wrong abstention at 0.67). The 2 IBM "off-topic" keyword matches ("Which
planet has the most moons?", "How do I grow tomatoes on a balcony?") also score high
semantically (0.716, 0.767): the large IBM corpus contains related sample material, so they pass
the pre-check at any threshold and the model has to abstain on them.

## Full corpus in the dev database

`import_datasets ibm --sample all` (1,094 queued, 50 unchanged) and `wix --sample bench` (500
queued), then the host worker plus the Compose worker sharing the queue (`SKIP LOCKED`):
**1,744 jobs `succeeded`, 0 failed**; ibm-demo 1,144/1,144 indexed (4,496 chunks), wix-demo
500/500 (1,069 chunks); max 450 tokens, 0 over 510. Same chunk counts as `atlas_bench`. The
Wix question manifest was rewritten with an identical SHA-256 (`28d39fba…`): the seeded
selection is deterministic.

One leftover found here: the 1 IBM document from the smoke set kept its
`{{ document.title.text }}` title, because dedup skipped its unchanged content. Registration
now also updates the title and source URL of unchanged documents (no job; chunks don't contain
the title), test `test_reimport_with_a_corrected_title_updates_it_without_reindexing` (failed
before the fix). Re-import: "0 queued, 1144 unchanged"; template titles: 0.

## M6b: answer quality vs Gemini alone (approved run; graded)

`POSTGRES_DB=atlas_bench uv run --group data python -m evaluation.answers --run` (approved: at
most 40 calls). Fixed subset (seed 13): 10 IBM test + 10 Wix test questions. Each question
answered twice with the same model and settings (`gemini-3.5-flash-lite`, minimal thinking):
**rag** = our full workflow (hybrid, top 5, evidence check, validated citations); **llm_only**
= the question alone, no sources. Calls spaced ≥ 5 s.

Run record (`evaluation/results/answers-20261218T123056Z/summary.json`):

| | Value |
|---|---|
| Answers | 40 (20 questions × 2) |
| Model calls succeeded | 37 |
| Provider failures | 3: `503 UNAVAILABLE` "model is currently experiencing high demand" ×2 (after the client's 2 retries), dropped connection (`RemoteProtocolError`) ×1; recorded, not retried (would exceed the approved 40) |
| Evidence check | passed for all 20 rag questions (no pre-generation abstention) |
| Model abstained | rag 3, llm_only 1 |
| Tokens | 37,962 input + 2,916 output (rag ≈ 1,700–2,240 input per call; llm_only ≈ 70–90) |
| Cost | ≈ **$0.019** at paid prices ($0.30 / $2.50 per 1M); $0 on the free tier |
| rag end-to-end latency | P50 **2,575.9 ms**, P95 **10,248.8 ms** (20 questions, laptop, includes the failed call's retries) |

**Grading (yours):** open `evaluation/results/answers-20261218T123056Z/grading.html` in a
browser (offline, no network requests). One card per answer, shuffled, method hidden: question,
reference answer, the answer (its `[S1]` markers open the cited passage), the passages, then
one-click grade (correct / partial / incorrect / abstained) and citation support, with keyboard
shortcuts and autosave in the browser. Rows without an answer are pre-filled: the 3 provider
errors are locked as `error`, the 4 declined answers start as `abstained`. Click **Download
graded CSV**, then:

    uv run --group data python -m evaluation.answers \
        --report evaluation/results/answers-20261218T123056Z --sheet ~/Downloads/grading_sheet_graded.csv

The same rows are in `grading_sheet.csv` for grading in a spreadsheet. Blinding is partial:
answers with citations and passages are visibly the rag ones; only the label and order are
hidden. (The page's script was exercised
headlessly in Node with a minimal DOM: 40 cards, grading by click and keyboard, 40/40 progress,
CSV export read back by `--report`. It was not viewed in a real browser here: none is installed.)

### Results (20 questions per condition)

Graded by hand in `grading.html`, blind to the method label (`grading_sheet_user.csv`). I
revised 9 grades after a second look, all toward the reference (notes in the sheet). Via
`--report`:

| Condition | Dataset | correct | partial | incorrect | abstained | error |
|---|---|---|---|---|---|---|
| rag | IBM | 5 | 1 | 0 | 3 | 1 |
| rag | Wix | 6 | 4 | 0 | 0 | 0 |
| **rag** | **both** | **11** | 5 | **0** | 3 | 1 |
| llm_only | IBM | 3 | 3 | 2 | 1 | 1 |
| llm_only | Wix | 1 | 6 | 2 | 0 | 1 |
| **llm_only** | **both** | **4** | 9 | **4** | 1 | 2 |

Citation support (rag answers with sources): 15 yes, 1 partly, of 16.

- **rag gave no incorrect answers**; Gemini alone gave 4, each contradicting the reference or
  inventing a feature (A11: says the Sim Eval node doesn't exist; A21: an option the reference
  doesn't have; A22: says unsaved Prompt Lab text survives a refresh, the reference says it is
  deleted).
- Correct answers: rag 11, Gemini alone 4.
- rag declined 3 IBM questions (random seed, unsaved Prompt Lab text, repetitive text) that
  Gemini alone answered; 2 of those standalone answers are correct, so rag's caution cost real
  answers. Gemini alone declined 1 (Bayes Net properties), which rag answered partially.
- 20 questions per condition, one grader: illustrative, not statistically significant.

## Problems found during M6

1. **Wix keyword search returns nothing for most questions** (see above). Found by questioning a
   suspicious exact 0.000, not by assuming it was a bug: 27/30 queries return no documents.
2. **Template titles:** the IBM import now replaces `{{ document.title.text }}` with the
   document's first heading (promised in M3).
3. **WixQA has no test split:** dev/test were fixed once by seed, with question hashes checked on
   every load, so the split can't drift silently.
4. **Calibration on the full corpus differs from the smoke set:** IBM off-topic questions now
   reach 0.767 similarity and 2 keyword-match, so a threshold alone can't reject every off-topic
   question in a large corpus.

## Known limitations

- 30 test questions per workspace: wide intervals; differences between hybrid and semantic are
  within noise. Reported as a subset benchmark, not a general claim.
- The Wix subset is 500 of 6,221 articles (gold + seeded distractors); a bigger haystack would
  likely lower Wix scores.
- Keyword retrieval's all-terms rule fails on conversational questions; a different query
  formulation would be a new decision (measured on tuning splits only).
- Binary relevance, document level; chunk-level quality (whether the *right passage* is in the
  context) is not measured.
- Latency is laptop-only and single-user.
- M6b: 20 questions is a small, illustrative subset; 3 of 40 answers failed on the provider side;
  blinding is partial (citations reveal rag); one grader.

## Ownership task

`evaluation/metrics.py` is mine to own (Recall, MRR, nDCG, percentile, bootstrap). I walk through it with
the M6 section of the walkthrough and the hand-computed tests, then record the review in
`docs/DECISIONS.md`.

## Final check

ruff "All checks passed!" (102 files formatted), mypy "Success: no issues found in 97 source
files", pytest "264 passed, 1 deselected" (248 before M6 + 16 new: metrics 8, benchmark 3,
answer evaluation 4, title re-import 1; the deselected one is the Gemini cloud test).
