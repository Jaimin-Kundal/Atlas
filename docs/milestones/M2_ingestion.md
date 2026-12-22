# Milestone 2: Ingestion pipeline (datasets → chunks)

**Status:** implemented on branch `m2-ingestion`, 17–18 Dec 2026.
**Scope:** dataset inspection, pinned dataset import (IBM 50-document smoke set), the official
bge-small model at a pinned revision, Markdown/HTML/text/PDF parsing, token-aware chunking with
LangChain, a PostgreSQL job queue with leases and fencing, the worker, admin uploads
(`POST /documents`), job status (`GET /jobs/{id}`), local/S3 storage, a reindex script, tests.
No AWS calls (S3 is tested with moto), no Gemini.

## Acceptance criteria and evidence

| # | Criterion | Evidence |
|---|---|---|
| 1 | 50 IBM docs indexed, 0 chunks over 510 tokens | Live DB: 50 documents `indexed`; 388 chunks; tokens min 5 / avg 265 / max 450; `over_510 = 0` |
| 2 | Re-import creates no duplicates | `test_reimporting_identical_content_creates_nothing`, `test_same_upload_twice_is_deduplicated`; mutation check (dedup disabled) makes both fail |
| 3 | Worker killed mid-job → lease expires → job reclaimed | `test_killed_worker_job_is_recovered_after_lease_expiry` starts a real worker process, SIGKILLs it during embedding, waits for the lease to expire; a second worker finishes the job (`succeeded`, attempts 2) |
| 4 | Failing embedder → `failed` with an error after N attempts | `test_failing_embedder_fails_job_after_max_attempts`: 3 attempts, then `failed`, `last_error = "RuntimeError: embedding backend unavailable"`, document `failed` |
| 5 | Uploaded PDF keeps page numbers | `test_pdf_chunks_keep_page_numbers` (pages 1 and 2), `test_pdf_keeps_page_numbers` (empty page skipped, numbering kept) |
| 6 | Non-admin 403, oversized 413, unsupported 415 | `test_upload_api.py`: member 403, anonymous 401, oversized 413 (endpoint and Content-Length middleware), six bad/mismatched files 415 |
| 7 | Throughput measured | Host worker, this laptop (x86_64): 50 docs in ~34 s ≈ **88 docs/min**, worker peak RSS ~480–530 MB. EC2 t4g.small will be slower: **not measured yet** |
| — | Lint, types, tests | ruff "All checks passed!", mypy "no issues found in 58 source files", pytest "96 passed" |

Also proven by mutation: removing the fencing check makes
`test_stale_worker_cannot_commit_after_takeover` fail.

## What the real data showed (inspection first, as the plan required)

- IBM `correct_answer_document_ids` is a **string**, not a list; every question has exactly one
  gold document, all present in the corpus. Normalized to a list anyway.
- WixQA expert questions have 1–3 gold articles each, all present in the corpus.
- Licenses confirmed from the dataset cards: IBM **apache-2.0**, WixQA **mit** (the dataset
  metadata itself had an empty license field).
- IBM Markdown escapes punctuation (`API\.`); the parser unescapes it.
- Pinned revisions: IBM `f7da4b6d…`, WixQA `d662dc42…` (`evaluation/manifests/`).

## Problems found and fixed during M2

1. **fastembed's "bge-small" is not the official model.** It silently uses a third-party
   quantized conversion. Switched to the official BAAI ONNX weights at a pinned revision (ADR-012).
2. **Queue FIFO was overclaimed.** `created_at` is the *transaction* start time, so jobs enqueued
   together tie. Documented the real semantics; the test now enqueues separately.
3. **Wrong test assumption about overlap.** Joining chunks duplicates their overlap; the test now
   checks that chunks tile the text in order without gaps.
4. **WordPiece `[UNK]` behaviour:** a >100-character run without whitespace is one token. Token
   counts stay exact (no truncation), but such strings are invisible to semantic search. Documented
   limitation (ADR-012) with a test.
5. **Chunk quality:** per-heading splitting made 46 chunks under 10 tokens (e.g. glossary letter
   "C"). Added **packing** of small same-page sections and dropping of punctuation-only fragments:
   741 → 388 chunks, average 142 → 265 tokens.
6. **Re-indexed documents lost their `indexed` status** (found in review, 18 Dec). Registration
   kept an indexed document `indexed`, but `claim_next` then set it to `processing`, although its
   old chunks stay searchable until replaced. `claim_next` now leaves `indexed` documents alone.
   `test_indexed_document_stays_indexed_while_reindexed` failed before the fix
   (`'processing' == 'indexed'`) and passes after; `test_new_document_is_processing_while_claimed`
   keeps the normal case covered.

---

## Walkthrough

Moved to [`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#m2-ingestion), which keeps the
explanations of every milestone in one place. This file keeps the evidence.

## Known limitations
- Long whitespace-free strings are one `[UNK]` token: invisible to semantic search (ADR-012).
- Retries are immediate, without backoff (fine at this scale).
- A document whose re-index finally fails shows `failed` while its previous chunks are still
  searchable (ADR-013).
- An upload whose database commit fails leaves an orphaned stored file (cleaned up by the delete
  flow in M5).
- Chunked uploads without `Content-Length` are spooled to disk before the size check; Caddy's
  request limit covers this in M8.
- Throughput was measured on this laptop only; EC2 numbers come in M8.

## Ownership task
I review the claim SQL and fencing in `backend/ingestion/jobs.py` (the plan asks me to be able to
explain transactions and job leasing) and record the review in `docs/DECISIONS.md`. The
explanation, with a failure timeline and review questions, is in
[`docs/WALKTHROUGH.md`](../WALKTHROUGH.md#backendingestionjobspy-the-job-queue-in-depth).
