# PRISM RAG - Improvement Plan

Ordered, one-at-a-time work plan. Each item is independent and commit-sized unless a
dependency is noted. Work top to bottom: data-corrupting bugs first (they poison the
corpus permanently and are invisible until you audit), then honesty/correctness, then
hygiene, then architecture.

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done

---

## Phase 1 - Data integrity (ingest side)

Bugs here silently corrupt stored data. Everything downstream is untrustworthy until
they're closed.

### [x] 1. Stop writing zero vectors into the corpus
**Files:** `pdf_pipeline.py:154-230`

**Problem:** `_embed_batch` pads any missing index with `[0.0] * 768` (line 180), and
`_generate_embeddings` substitutes zero vectors for a whole failed batch (lines 220, 228).
`process_pdf` then marks the document `"ready"`. Those chunks are permanently
unretrievable - cosine similarity against a zero vector is 0 for every query - and nothing
surfaces the failure. A transient 429 during ingest silently guts a textbook.

**Change:**
- Add a module-level `EmbeddingError` exception.
- `_embed_batch`: raise if the response omits any input index, instead of padding.
- `_generate_embeddings`: retry each batch up to 3 times with exponential backoff; raise
  `EmbeddingError` if a batch still fails. Never return a placeholder vector.
- `process_pdf`: let the existing `except` set `status="failed"` with a message naming the
  failed batch. No partial insert - embed everything before the first `insert_many`.

**Verify:** force a failure (bad API key) → document ends `failed` with a clear message,
and zero `TextEmbedding` docs are inserted for it.

**Risk:** low. Strictly converts silent corruption into a loud failure.

---

### [x] 2. Update module counters after ingestion
**Files:** `pdf_pipeline.py:384-390`, `rag_studio.py:340-346`

**Problem:** `process_pdf` never touches `RAGModule.document_count` / `chunk_count`. Only
`delete_document` recomputes them, so every module reports 0 documents until someone
deletes one.

**Change:** after a successful ingest, recompute both counters for the module (same
`count()` queries `delete_document` already uses) and bump `updated_at`. Extract the
recompute into a shared helper so the two call sites can't drift.

**Verify:** upload a PDF → `GET /modules` shows non-zero counts once status is `ready`.

**Risk:** low.

---

## Phase 2 - Retrieval honesty

The system's stated value is that it abstains rather than guesses. These three items are
places where it currently claims confidence it hasn't earned.

### [x] 3. Recency fallback must report `source_found=False`
**Files:** `rag_service.py:632-639`, `rag_service.py:669-674`

**Problem:** both recency-fallback returns use `bool(fallback_texts)` as `source_found`.
The recency path returns chunks sorted by *upload date* with no relation to the query - the
lowest-quality result the system can produce - and it bypasses the grader entirely, yet it
reports `True`. The worst path is the most confident one.

**Change:** return `False` from both. Consider promoting the return to a small enum or
adding a `degraded: bool` so callers can distinguish "graded, nothing relevant" from
"retrieval broke, this is guesswork."

**Verify:** kill Mongo's search indexes → response carries `source_found=False`.

**Risk:** low. May increase abstentions - that is the intended behavior.

---

### [x] 4. Never search with a zero query vector
**Files:** `rag_service.py:109-137`, `rag_service.py:619-627`

**Problem:** `_get_query_embedding` returns `[0.0] * 768` on failure. `_local_vector_search`
happens to filter it out via `_score > 0.0`, but Atlas `$vectorSearch` will return *some*
nearest neighbours for a zero vector - arbitrary chunks that then enter RRF fusion as a
legitimate ranked list, diluting the BM25 results that were fine.

**Change:** return `Optional[List[float]]` (`None` on failure). In `retrieve_context`, when
the embedding is `None`, skip the vector leg entirely and run BM25-only, logging a warning.
Pass an empty list to `_rrf_fuse` so fusion degrades to pure BM25 ranking.

**Verify:** break the embeddings endpoint → logs show BM25-only retrieval, results are
still sensible rather than random.

**Risk:** low.

---

### [x] 5. Stop truncating the text the grader is grading
**Files:** `rag_grader.py:65`

**Problem:** parents target ~2400 chars (`pdf_pipeline.py:106`, 600 tokens × 4) but the
grader sends `chunk[:2000]`. The tail of every full-size parent is invisible to the
relevance decision, so a chunk whose only relevant passage sits in the last 400 chars gets
dropped.

**Change:** grade the **child** chunk rather than the parent. The child is what actually
matched retrieval, it is ~600 chars (no truncation), and it's cheaper. This requires
`retrieve_context` to grade *before* parent expansion - swap steps 4 and 5 in the pipeline
so grading filters the fused child docs, then expand only the survivors. Bonus: fewer
parent fetches.

**Verify:** a query whose answer lives at the end of a long parent section still returns it.

**Risk:** medium - reorders the pipeline. Do this one on its own and re-check
`_expand_to_parents` still receives the same dict shape.

**Depends on:** nothing, but do it after #3 and #4 so the pipeline has one change at a time.

---

### [x] 6. Surface when grading did not actually run
**Files:** `rag_grader.py:107-110`, `rag_service.py:649-663`

**Problem:** the grader fails open (keeps the chunk on any error) - defensible, but it makes
"the grader is down" indistinguishable from "everything passed." Callers present unverified
context with full confidence.

**Change:** have `_grade_single_chunk` return a tri-state (`relevant` / `irrelevant` /
`errored`), and `grade_chunks` return a `graded: bool` that is `False` when any call
errored. Thread it through `retrieve_context`'s return so the API/UI can hedge.

**Verify:** block the grader endpoint → response carries `graded=False` while still
returning chunks.

**Risk:** low, but it changes the public return signature of `retrieve_context` - update
call sites in the host app.

---

## Phase 3 - Correctness and hygiene

Smaller, independent, no ordering constraints among themselves.

### [x] 7. Fix the cache key and add invalidation
**Files:** `rag_service.py:56-104`

**Problem:** the key hashes only query + module. `top_k=3` and `top_k=20` collide for 5
minutes. Nothing invalidates on upload or delete. No embedding-model version in the key, so
swapping models serves results from the old vector space.

**Change:** include `top_k` and an `_EMBED_MODEL_VERSION` constant in the key. Add a
`invalidate_module_cache(module_id)` helper (Redis `SCAN` + `DEL` on the `rag:<module>:*`
prefix) and call it from `process_pdf` on success, `delete_document`, and `delete_module`.

**Verify:** upload a doc → the next identical query reflects the new content immediately.

---

### [x] 8. Preserve RRF rank order in parent expansion
**Files:** `rag_service.py:545`

**Problem:** `result = legacy_texts + parent_texts` prepends chunks that had no parent
reference, putting them ahead of the top-ranked result. Since `build_rag_context` truncates
from the tail, low-ranked legacy text can push out the best match.

**Change:** build one output list in a single pass over `child_docs`, emitting either the
resolved parent text or the legacy child text at that document's rank position.

**Verify:** with a mixed corpus, the first returned chunk matches the top RRF-scored doc.

---

### [x] 9. Narrow the BM25 exception matching
**Files:** `rag_service.py:204-210`

**Problem:** `or "search" in error_str` matches virtually any error raised by a search
pipeline, so genuine Atlas failures are logged at INFO as "index unavailable" and the system
quietly degrades to regex search.

**Change:** match only on the specific index-missing signals (`"index not found"`,
`"no such index"`, and Atlas's numeric error code for it). Log anything else at
`warning`/`error` with the exception type.

---

### [x] 10. Make `RoleGuard` honor its argument
**Files:** `rag_studio.py:25-26`

**Problem:** it accepts `roles` and unconditionally returns `require_role(UserRole.ADMIN)`.
Correct today, silently wrong the moment someone writes `RoleGuard(["editor"])`.

**Change:** map the strings to `UserRole` and pass them through - or delete the wrapper and
call `require_role(UserRole.ADMIN)` directly at each site. Prefer deleting it; the
indirection buys nothing.

---

### [x] 11. Clean up R2 objects in `delete_module`
**Files:** `rag_studio.py:182-208`

**Problem:** it deletes embeddings and PDF records but never removes the R2 blobs, unlike
`delete_document`. Every module deletion orphans storage.

**Change:** collect the `r2_key`s of the module's documents and batch-delete them via
`delete_files_from_r2_by_urls` before deleting the records, skipping `local://` keys.
Wrap in try/except - storage cleanup failure should not block the DB delete.

---

### [x] 12. Fix the model docstring that contradicts the code
**Files:** `rag.py:118-122`

**Problem:** it states parent chunks "are searched only through BM25," but `_bm25_search`
hard-filters `chunk_type == "child"` (`rag_service.py:157`). Parents are never searched at
all - they are fetch-only. Anyone tuning retrieval will trust the docstring and lose an hour.

**Change:** correct the docstring to say parents are retrieval-invisible and exist purely as
expansion targets.

---

## Phase 4 - Architecture

Larger work. Do the eval harness first: every item after it is tuning, and tuning without
measurement is guessing.

### [x] 13. Evaluation harness
Build a golden set of ~50 question / expected-answer / expected-source triples from the real
corpus. Wire up RAGAS (context precision, context recall, faithfulness, answer relevancy)
plus a plain retrieval hit-rate@k script. Every constant currently unfalsifiable - `_RRF_K = 60`,
`top_k = 5`, the 6000-token budget, the 20-token child overlap, the 600/150 parent-child
sizes - becomes measurable. Run it before and after each item below.

**Note:** the golden set is domain work and needs a subject-matter expert; budget time for it.

### [ ] 14. Cross-encoder reranker, demote the LLM grader
Highest-value change in this phase. Today relevance costs N parallel LLM calls returning one
bit each. Replace with a reranker (`bge-reranker-v2-m3` self-hosted, or Cohere Rerank): one
pass, continuous scores, ~10-50× cheaper, better at relevance than a small instruct model.
Then over-fetch properly - feed 30-50 candidates into the reranker and keep the top 5. Hybrid
retrieval's recall advantage is currently wasted by fusing only ~10 candidates. Keep the LLM
grader as an optional second gate behind a threshold.

**Depends on:** #13 to prove the gain, #5 (grading moves pre-expansion) for the right insertion point.

### [ ] 15. Return citations instead of bare strings
`retrieve_context` returns `List[str]`. A medical product needs `pdf_id`, filename, page
number and section per chunk so users can verify. Introduce a `RetrievedChunk` dataclass.
Prerequisites: preserve page boundaries in `_extract_text_from_pdf` (it joins pages with
`\n\n` at `pdf_pipeline.py:249` and destroys the mapping - track char offsets per page), and
populate `section_title`, which exists on the model (`rag.py:141`) but is never written by
the pipeline.

### [ ] 16. Query-processing layer — *partially delivered by #21*
**Still open:** history-aware query rewriting. **Now done:** the corrective retry
(reformulate once on `source_found=False`) ships inside `rag_agent.py`, and query
expansion ships as #20. What remains is condensing recent conversation turns into a
standalone query before retrieval — without it, follow-ups like "and the dosage?" still
retrieve nothing useful. That is the highest-value piece of this item for a chatbot, and
it is untouched.

The README's pipeline diagram promises "[Query Processing] - rewrite / expand if needed" and
Layer 2 claims low-confidence retrievals trigger query expansion. Neither exists in code -
this is the largest gap between the documented and actual architecture. Add: (a) history-aware
query rewriting, condensing recent turns into a standalone query - without it, follow-ups like
"and the dosage?" retrieve nothing useful; (b) on `source_found=False`, rewrite once and
re-retrieve before abstaining. That closes the "corrective" half of Corrective RAG, which
currently detects failure but never corrects it.

### [ ] 17. Move ingestion to a real queue
`BackgroundTasks` holds the full 50 MB in a closure and dies with the worker - a restart
mid-embed strands the document in `"processing"` forever, with no retry and no reaper. Move to
ARQ (async-native, Redis-backed, Redis is already a dependency). Adds retries, a dead-letter
path, and lets embedding batches run concurrently instead of the current sequential loop with
`sleep(0.5)` between them.

### [ ] 18. Upgrade PDF extraction
PyPDF2 is deprecated (→ `pypdf`) and handles multi-column medical layouts, tables and figures
poorly; scanned material yields nothing and fails outright. Move to PyMuPDF with layout
awareness, add a Tesseract OCR fallback when a page returns near-zero text, and detect headings
to feed #15.

### [ ] 19. Asymmetric query/document embeddings
Both call sites send raw text with identical parameters. Most modern embedding models expect a
task prefix or `task_type` (`RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT`); using neither costs
accuracy for free. While here, verify OpenRouter actually serves `google/gemini-embedding-2` on
`/embeddings` - that endpoint's model coverage is thin, and if it 404s everything silently
degrades to the zero-vector path closed in #1 and #4.

### [x] 20. RAG-Fusion (multi-query variant) - *README roadmap*
Generate N deterministic query variants with one LLM call, retrieve for each, and fuse all
2N ranked lists. Cheap to build here: `_rrf_fuse` already accumulates `1/(k+rank)` across
lists - it just does it twice, inline. Generalize the signature to
`_rrf_fuse(ranked_lists: Sequence[List[Dict]], top_k, k)` and the fusion body is unchanged.

Constraints: generate variants at temperature 0 and cache them by query hash, or the
retrieval cache never hits. Cost is N× search plus a serial LLM round trip before retrieval
can start - material on a pipeline already at 2-5s.

Honest expectation: published RAG-Fusion gains are mostly measured against vector-only
baselines. With a BM25 leg already catching exact-terminology misses *and* a reranker in
front, the marginal gain may not justify 4× the search load. Sequence it after #14 so the
eval measures it against a strong baseline, and be willing to reject it.

### [x] 21. Agentic loop for multi-step queries - *README roadmap*
Highest complexity and highest risk on this plan; do it last.

The Phase 2 flags are the control signals it needs: `source_found=False` → reformulate and
retry; `graded=False` → don't trust the gate; `degraded=True` → the pipeline was impaired,
so don't conclude the corpus lacks an answer. Without these a loop cannot distinguish "no
answer exists" from "retrieval broke," and will burn its whole budget on an outage.

Design choices that matter more than the framework: prefer explicit decomposition into
sub-questions over open-ended ReAct (more predictable, far easier to evaluate); enforce a
hard iteration cap of 3-4, since unbounded loops make latency and cost unpredictable and the
failure stays invisible until the bill arrives; stream per-step status to the UI, because
three iterations is 10-15s and silence reads as a hang.

Note this partially subsumes #20 - a model that reformulates and retries is a targeted
version of blind multi-query fan-out - and it subsumes the corrective retry sketched in #16.
Build the cheap one first and let the eval decide whether the expensive one is still needed.

**Depends on:** #13, with multi-hop questions in the golden set. Without those you cannot
tell whether the loop helps or just costs more.

---

## Suggested sequencing

1. Phase 1 (#1-2) - one session, low risk, stops ongoing corruption.
2. Phase 2 (#3-6) - one session each for #5 and #6 (they change signatures/ordering).
3. Phase 3 (#7-12) - batch freely, they're independent.
4. #13 before anything else in Phase 4 - everything after it is tuning, and tuning without
   measurement is guessing.
5. #14 → #15 → #16 in that order; #17-19 can interleave whenever convenient.
6. #20, then #21 last. Both are on the README roadmap. They overlap: #21 subsumes much of
   #20 and all of #16's corrective retry, so measure after each rather than committing to
   both up front. Expect to keep only one.

### Roadmap cross-reference

The README's three open roadmap items map onto this plan as:

| README roadmap item | Plan item |
|---|---|
| Evaluation benchmarks (RAGAS integration) | #13 |
| RAG-Fusion (multi-query variant) | #20 |
| Agentic loop for multi-step queries | #21 |

Items #1-12 and #14-19 are additional work not on the README roadmap - #1-12 are defects
found in the current implementation, #14-19 are gaps between what the README describes and
what the code does.
