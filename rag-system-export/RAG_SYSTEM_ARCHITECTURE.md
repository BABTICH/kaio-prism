# The Medosa RAG System — Full Architecture

> A zero-hallucination retrieval-augmented generation system.
> This document describes the design end to end so the system can be rebuilt
> from scratch in a new repository.

---

# Part I — General Overview

## 1. What problem this solves

A normal AI assistant invents answers. It sounds confident, cites nothing, and
is wrong in ways a student cannot detect.

A **retrieval-augmented** system fixes half of it: before answering, it looks up
real documents and shows you where the answer came from.

That still leaves a gap. Retrieval can return *irrelevant* passages, and a
language model will happily stitch them into a confident, wrong answer. The
model has no obligation to be careful.

This system closes that gap with a second, independent model whose only job is
to check the first one. If the check cannot be completed, the system refuses.
**It fails closed — a broken check counts as a failed check.**

## 2. The one-sentence idea

> Every claim in the answer must be traceable to a numbered passage,
> a separate model verifies that traceability claim by claim,
> and if anything along the way is uncertain, the system says
> "I cannot find this" instead of guessing.

## 3. The full pipeline at a glance

There are **two separate pipelines**. They run at different times and must not
be confused.

### Pipeline A — Ingestion (runs once per uploaded file)

| # | Stage | What happens |
|---|---|---|
| 1 | Accept | A Markdown, PDF or text file arrives |
| 2 | Store | File bytes are saved to object storage |
| 3 | Extract | Text is pulled out of the file |
| 4 | Parse | Headings are recognised, building the document outline |
| 5 | Split into sections | Document is cut at heading boundaries |
| 6 | Build parent chunks | Coherent sections become the units shown to the model |
| 7 | Build child chunks | Each parent is split into smaller overlapping windows |
| 8 | Embed children | Every child becomes a 1024-dimension vector |
| 9 | Index | Vectors go into a vector index; text goes into a full-text index |
| 10 | Mark ready | Document becomes searchable |

### Pipeline B — Question answering (runs on every question)

| # | Stage | What happens | Fails closed? |
|---|---|---|---|
| 1 | Gate the turn | Decide whether this message should search at all | — |
| 2 | Embed the question | Question becomes a vector | yes |
| 3 | Dual retrieval | Vector search + keyword search, in parallel | yes |
| 4 | Fuse | Merge both ranked lists into one | — |
| 5 | Rerank | A cross-encoder rescores every candidate for true relevance | degrades |
| 6 | Abstain gate | Drop everything below a relevance floor | **yes** |
| 7 | Generate | A model writes the answer, citing passages as `[c1]`, `[c2]` | yes |
| 8 | Verify | A **different** model checks each claim against its citation | **yes** |
| 9 | Repair once | If some claims failed, ask for a rewrite removing them | yes |
| 10 | Abstain | If still not fully verified, refuse | **yes** |

## 4. Why "fail closed" is the central design decision

Most RAG systems are built to maximise the answer rate. This one is built to
make the **wrong-answer rate zero**.

The difference shows up in every fallback decision:

| Situation | A typical RAG system | This system |
|---|---|---|
| No passages found | Answers from general knowledge | **Refuses** |
| Passages irrelevant | Answers anyway | **Refuses** (score floor) |
| Model cites nothing | Shows answer, no sources | **Refuses** (uncited claim) |
| Verifier times out | Assumes answer is fine | **Refuses** |
| Verifier returns garbage | Ignores it | **Refuses** |
| Repair itself fails | Returns original answer | **Refuses** |

The trade-off is honest: some answerable questions will be refused if the
evidence is weak. That is accepted deliberately.

## 5. The four independent safety layers

Each layer can refuse on its own. A flaw in one does not open the system.

| Layer | Model involved | Protects against |
|---|---|---|
| **1. Retrieval floor** | none (uses scores) | Answering from irrelevant documents |
| **2. Citation contract** | generator | Prose with no traceable source |
| **3. Independent verification** | verifier | Confident claims the passage does not support |
| **4. Fail-closed plumbing** | none (engineering) | Any infrastructure failure |

## 6. The models and what each one does

| Role | Model | Reasoning model? | Runs when | Job |
|---|---|---|---|---|
| **Embedding** | `qwen/qwen3-embedding-8b` | no | upload once, question each time | turn text into 1024-dim vectors |
| **Reranker** | `cohere/rerank-5-fast` | no | every question | score passage relevance 0.0–1.0 |
| **Generator** | `deepseek/deepseek-v4.1-flash` | **yes** | every question | write the cited answer |
| **Verifier** | `openai/gpt-4.1-mini` | **no** | every question (1–2×) | check each claim |

### Why the verifier must not be a reasoning model

This was measured, not assumed. The same verification prompt, four runs:

| Run | Reasoning tokens consumed | Latency | Result |
|---|---|---|---|
| 1 | 3,610 | 9 s | truncated |
| 2 | 5,071 | 22 s | truncated |
| 3 | 5,954 | 35 s | truncated |
| 4 | 3,028 | 12 s | truncated |

The model spent its entire output budget *thinking* and never produced the
answer, returning `content: null`. Because `max_tokens` counts hidden reasoning
tokens, no cap reliably fixes this — the reasoning length is unpredictable.

With a non-reasoning verifier instead:

| Model | Reasoning? | Success | Latency | Completion tokens |
|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash` | yes | unreliable | 9–35 s | 3,000–6,000 |
| `openai/gpt-4.1-mini` | no | 3/3 | **2.3 s** | **69** |
| `anthropic/claude-haiku-4.5` | no | 3/3 | 2.6 s | 112 |
| `qwen/qwen3-235b-a22b-2507` | no | 3/3 | 2.8 s | 51 |

The verifier only has to emit a small JSON object. It is a proofreader, not a
thinker. Using a reasoning model there was ~85× more expensive and broke the
pipeline.

### Why the generator uses a different model from the verifier

| | Generator | Verifier |
|---|---|---|
| Must be creative | yes | no |
| Produces | long prose, FR/EN | ~220 characters of JSON |
| Needs deep reasoning | yes | no |
| Cost sensitivity | medium | high (runs every request) |

Using **two different models** is also a safety property: a model is much less
likely to confirm its own mistake. Independence is the point.

## 7. Cost and latency per question

| Stage | Typical cost driver | Typical latency |
|---|---|---|
| Embed question | 1 short embedding call | 0.3–1 s |
| Retrieve | 1 database query | 50–200 ms |
| Rerank | 1 cross-encoder call | 0.3–1 s |
| Generate | reasoning model, up to 1,500 tokens | 3–20 s |
| Verify | small JSON request ×1–2 | ~2.3 s each |
| **Total** | | **6–28 s** |

Verifier cost dominates many requests because it runs repeatedly. Replacing a
reasoning model there reduced its token usage by roughly 85×, which is why the
dedicated verifier model matters for budget.

## 8. Where each model is configured

Settings resolve **database first, environment second**.

| Slot | Database key | Environment fallback | Purpose |
|---|---|---|---|
| Verifier | `medbot_verifier_model` | `LLM_VERIFIER_MODEL` | claim checking |
| Reranker | `medbot_rerank_model` | `RERANK_MODEL` | passage rescoring |
| Generator (fast) | `medbot_flash_model` | `LLM_FLASH_MODEL` | answer writing |
| Generator (pro) | `medbot_pro_model` | `LLM_PRO_MODEL` | higher tier |
| Embedding | — | `EMBEDDING_MODEL` | vectorisation |

Storing a model in the database means it can be retuned from an admin screen
**without a redeploy**. An explicitly empty rerank value is meaningful — it
selects the chat-judging fallback.

## 9. When the pipeline runs at all

The expensive pipeline is not invoked for every message.

| Input | Retrieval runs? |
|---|---|
| Message with an explicit `@module` mention | **yes** — always |
| Ordinary question ≥ 12 characters | **yes** — automatic |
| Greeting or acknowledgement (`hi`, `salut`, `merci`, `ok`) | no |
| Slash command such as `/summarize` | no |
| Message under 12 characters | no |

Automatic retrieval is on by default. Turning it off would mean ungrounded
answers whenever a user forgets to mention a module — the opposite of the goal.

## 10. Measured behaviour

Live evaluation on a 10-document corpus with 60 questions:

| Metric | Result |
|---|---|
| Recall@5 (golden set, 40 questions) | **100%** |
| MRR | **1.000** — correct document always at rank 1 |
| Answer rate (answerable questions) | 100% |
| Median latency | 9.0 s |
| Verifier-unavailable errors | **0 in 76 requests** |

### An important caveat about abstention measurement

The harness counted any non-empty answer as a "fabrication", reporting 80%.
Reading all 16 such answers showed a different reality:

| Actual behaviour | Count |
|---|---|
| Correct refusal, phrased in prose | 14 |
| Trap question mislabelled — the corpus *did* contain the answer | 1 |
| Genuinely wrong answer | 1 |

Verbatim example of a correct refusal:

> "Container CN-8844-KL does not appear anywhere in the course material, so I
> can't give you its temperature, contents or seal status."

The model refused correctly. It simply refused **with words** rather than
returning the empty-abstain envelope.

**This exposes a real design lesson for the new repository:** a refusal must be
reported through a machine-readable signal, not only through prose. See
Part III, Section 15.

## 11. What the system does NOT do

| Not done | Why |
|---|---|
| Answer from general knowledge | Every claim must be sourced |
| Store conversation answers as facts | Not part of the index |
| Train or fine-tune | All three model roles use hosted inference |
| Guarantee an answer exists | Refusal is a valid, expected outcome |
| Trust the generator's own citations | A separate model re-checks them |
| Retry a slow verifier | A slow provider fails the same way twice |

---

# Part II — Deep Dive

> No code is described here. Every mechanism is explained in terms of
> behaviour, data and guarantees so it can be reimplemented in any language or
> stack.

## 12. Data model

The system stores **four kinds of records**.

### 12.1 Document

The top-level unit — one uploaded file.

| Field | Purpose |
|---|---|
| Identity | unique identifier |
| Title | human-readable display name |
| Filename | original file name, kept for diagnostics only |
| Storage key | where the original bytes live |
| Module reference | which knowledge collection it belongs to |
| Status | `processing`, `ready`, `failed` |
| Failure reason | why ingestion failed, if it did |
| Chunk count | how many searchable units it produced |
| Attempt counter | how many ingestion attempts have run |
| Timestamps | created, updated, processing start |

**Status is the safety switch.** Only documents in `ready` state may ever be
retrieved. A document mid-ingestion or failed can never leak half-built
content into an answer.

### 12.2 Parent chunk

The **unit of context** — the block of text handed to the answer model.

| Field | Purpose |
|---|---|
| Identity | unique identifier |
| Document reference | owning document |
| Position | ordinal within the document |
| Section path | where it sits in the outline |
| Text | the full passage |
| Created | timestamp |

Parents are deliberately **large and coherent**. The model needs surrounding
context to answer well; a fragment of a sentence is useless.

### 12.3 Child chunk

The **unit of search** — what gets embedded and matched.

| Field | Purpose |
|---|---|
| Identity | unique identifier |
| Document reference | owning document |
| Parent reference | the parent it belongs to |
| Position | ordinal within the parent |
| Text | the window of text |
| Vector | 1024-dimensional embedding |
| Search vector | precomputed keyword index |
| Created | timestamp |

### 12.4 Why two levels — the parent/child split

This is the single most important structural decision.

| If you search on… | Problem |
|---|---|
| Whole document | vector too diluted, matches nothing precisely |
| Sentence | precise match, but no context to answer from |
| **Parent + child** | search small, **return large** |

The mechanism:

1. Embed **children** — small windows give sharp, precise vectors.
2. Match a question against children.
3. Return the **parent** of the winning child.

So precision comes from the child, and answer quality comes from the parent.
This is usually called *small-to-big retrieval*.

### 12.5 Answer trace

An audit record per answered question.

| Field | Purpose |
|---|---|
| Conversation reference | which chat it belongs to |
| User reference | who asked |
| Query | the question as asked |
| Outcome | `grounded`, `repaired`, `abstained` |
| Cited chunk identities | exactly which passages were cited |
| Top score | highest relevance seen |
| Gate | which layer decided the outcome |
| Latency | how long it took |
| Timestamp | when |

This exists so every answer can be audited after the fact. Without it you
cannot tell whether a refusal was a retrieval failure, a gate rejection, or a
verification failure.

## 13. Pipeline A — Ingestion in detail

### 13.1 Accepted formats

Markdown, PDF, plain text. Upload is rejected above 50 MB and outside these
formats. Format is detected from the filename before anything is charged to an
embedding model.

### 13.2 Text extraction

The file is pulled from storage and converted to plain text. For Markdown the
markup is preserved during parsing because **headings are structural**, and the
outline depends on them.

### 13.3 Duplicate detection

The extracted text is hashed. If another document already carries the same
hash, its chunks are **copied instead of re-embedded**. Re-uploading the same
content costs nothing in embedding tokens.

This matters: embedding is the slowest and most expensive part of ingestion.

### 13.4 Outline construction

The document is parsed into a tree of headings with their body text.

Headings are recognised using **level**, not just presence. A level-2 heading
following another level-2 heading produces **siblings**:

```text
Chapter
  Part A        ← sibling of Part B
  Part B
```

Naively appending would produce `Chapter > Part A > Part B`, falsely claiming
Part B lives under Part A. The parser keeps a level-aware stack so a new
heading pops everything at its level or deeper.

The resulting **section path** is the heading trail joined by a fixed separator,
for example:

`Anatomy of the Heart > Cardiac chambers > Left ventricle`

### 13.5 Section building with merge rule

Each section is measured in words. Sections shorter than **400 words** are
merged with neighbours, because a two-line section produces a useless vector.

When sections merge, the resulting path becomes their **common ancestor**, not
the deepest heading — otherwise a merged chunk would claim to sit under a
heading it only partly covers.

Hard ceiling: **700 words** per parent.

### 13.6 Child windowing

Each parent is split into windows of roughly **150 words**, with **25 words of
overlap**, capped at **200 words**.

Overlap exists so a sentence straddling a boundary is still fully present in
one of the windows. Without it, a key clause can be split in half and become
unretrievable.

Windows **do not cross section boundaries**. When a window would span two
sections, it ends early. Otherwise one vector would blend two unrelated topics.

### 13.7 Embedding

Children are embedded in batches of **40**.

The model is **instruction-aware**: queries and documents are embedded
differently. Questions are prefixed with a task instruction; documents are
embedded raw. This asymmetry is what the model was trained for and materially
improves matching.

Every vector is validated: if the returned dimension is not **1024**, the
whole ingestion fails rather than silently storing a mismatched vector.

Retry policy: **3 attempts**, exponential backoff starting at **400 ms**,
**30 s** timeout per attempt.

### 13.8 Atomic write

Parents and children are written in **one transaction**. The document is marked
`ready` only if that transaction commits.

This prevents the worst ingestion failure: a document half-present in the index,
returning partial and therefore misleading evidence.

### 13.9 Re-ingestion

Re-ingesting **replaces** the previous chunks entirely. It does not append.

Appending would leave old and new vectors side by side, so a changed chunking
strategy would produce two competing versions of the same passage.

## 14. Pipeline B — Question answering in detail

### 14.1 The turn gate

Before any model is called, the system decides whether to search at all.

Skip conditions:

- The message is a greeting or acknowledgement.
- The message is a slash command carrying its own semantics.
- The message is shorter than **12 characters**.

Everything else searches. An explicit module mention always searches, because
that is an unambiguous request to consult the corpus.

### 14.2 Query embedding

The question is embedded with the **query** instruction prefix, producing one
1024-dimension vector. This is the only time the embedding model runs during
question answering.

### 14.3 Dual retrieval — two arms

Two independent searches run over the **same** filtered set of ready chunks.

#### Arm 1 — semantic (vector)

Every chunk vector is compared to the question vector by distance. The
**60 nearest** are taken and ranked.

Vector search finds meaning. It matches "heart attack" to "myocardial
infarction". It fails on exact strings, rare codes and identifiers.

#### Arm 2 — lexical (keyword)

The chunk text is matched against the question using a **full-text index**
configured for the corpus language, with accent-insensitive normalisation.

The **60 strongest** are taken and ranked.

Keyword search finds exact tokens. It matches `CN-8842-KL` to `CN-8842-KL`.
It fails on paraphrase entirely.

#### Why both arms are necessary

| Query type | Vector arm | Keyword arm |
|---|---|---|
| "how does the heart pump blood" | **good** | weak |
| "CN-8842-KL" | weak | **good** |
| "anatomy of ventricule gauche" | good | good |

Neither arm alone is sufficient. A medical corpus contains both prose questions
and exact identifiers, so both are required.

#### Scoping

Both arms are restricted before ranking:

- **Document status** must be `ready`.
- Optional filters narrow to one module, one collection, or one document.

Filtering **before** ranking (not after) matters. Post-filtering the top 60 can
leave almost nothing when the scope is small.

#### Degraded mode

If the lexical arm is disabled or fails, the system runs vector-only and says
so. Quality drops; correctness does not, because verification still applies.

### 14.4 Fusion — Reciprocal Rank Fusion

The two ranked lists are merged by rank, not by raw score.

**Formula:**

```
score = 1 / (60 + rank_vector) + 1 / (60 + rank_lexical)
```

Where a chunk is missing from one arm, that arm contributes zero.

#### Worked example — a chunk ranked first by both arms

```
1 / (60 + 1) + 1 / (60 + 1)  =  0.01639 + 0.01639  =  0.03279
```

#### A chunk ranked first by one arm only

```
1 / (60 + 1) + 0            =  0.01639
```

#### A chunk ranked 30th in both

```
1 / (60 + 30) + 1 / (60 + 30)  =  0.01111 + 0.01111  =  0.02222
```

#### Why rank fusion instead of adding raw scores

| Problem with raw scores | Consequence |
|---|---|
| Vector distance range is arbitrary | Cannot be compared to keyword score |
| Keyword scores are unbounded | One arm silently dominates |
| Scales differ per query | Thresholds become meaningless |

Rank fusion sidesteps all of it: it asks only "how high did each arm place
this?", which is scale-free and stable.

#### Why 60

The constant **60** flattens the influence of very high ranks. With 60, moving
from rank 1 to rank 2 changes the contribution only slightly, so agreement
between arms beats dominance by one. It is the standard value and it is stable.

#### The number 60 appears twice with different meanings

| Constant | Value | Meaning |
|---|---|---|
| Fusion constant | 60 | softening in the formula |
| Candidates per arm | 60 | how many each arm retrieves |

They are unrelated. Changing one should not change the other.

### 14.5 Reranking

Fusion gives a good *candidate set*, not a good *order*. A cross-encoder then
rescoring is what makes the ordering trustworthy.

#### What a cross-encoder does

It reads the **question and the passage together** and outputs one relevance
number. Because both are seen at once, it can judge actual entailment rather
than mere similarity.

| Approach | Sees | Strength |
|---|---|---|
| Vector search | area of embedding space | fast, broad |
| Cross-encoder | question **and** passage jointly | accurate, narrow |

#### The two scoring paths

| Path | Endpoint | Output range | Typical speed |
|---|---|---|---|
| **Dedicated reranker** | rerank endpoint | **0.0–1.0** | fast |
| Chat judging | chat completion | **0–10 integer** | slower |

The dedicated path is preferred. The chat path remains as a fallback so a
rerank outage degrades quality instead of taking the assistant down.

#### The scale trap — a critical implementation detail

The two paths produce numbers on **incompatible scales**. A floor of 3 means
"barely acceptable" on the 0–10 scale, but "very strong" on the 0–1 scale.

The system therefore carries an explicit **scale label** alongside every score
and selects thresholds accordingly.

| Scale | Main floor | Rescue floor |
|---|---|---|
| 0–10 (chat judging) | 3.0 | 2.0 |
| 0–1 (cross-encoder) | **0.20** | **0.10** |

Getting this wrong is catastrophic in one direction or the other: apply 0.20 to
a 0–10 scale and *everything* passes; apply 3.0 to a 0–1 scale and *nothing* does.

#### Measured calibration for the 0–1 scale

Real measurement with `cohere/rerank-5-fast`:

| Case | Score |
|---|---|
| Correct passage | **0.79** |
| Near-duplicate decoy | **0.34** |
| Unrelated noise | **0.0019** |

That gap is what justifies a **0.20** floor: it sits safely between a decoy at
0.34 and noise at 0.0019.

#### Fallback ordering

If the dedicated reranker fails, the system falls back to **the fusion order**
rather than dropping passages. Degraded ordering is better than no evidence, and
verification still protects correctness.

#### Truncation

Passages are truncated to **1200 characters** before reranking, and at most
**40** candidates are sent. Truncation bounds cost; the full parent text is
still what the generator sees.

### 14.6 The abstain gate

The gate converts scored candidates into an **evidence-or-refusal** decision.

#### Decision order

1. **No candidates at all** → abstain.
2. **Any candidate above the main floor** → keep *all* that pass.
3. **Nothing passed, but the best clears the rescue floor** → keep **exactly one**.

#### Why the rescue keeps only one

A pile of weak passages is not evidence. Ten passages at 0.10 do not add up to
one passage at 0.20 — they are ten weak matches. Rescuing exactly one preserves
the "best guess" behaviour without manufacturing false confidence.

#### Why the rescue is scope-dependent

An explicit module mention means the user *told* us where to look. In that case
a weak match is worth rescuing — it is the best answer within the named scope.
Without a mention, a weak global match is more likely to be noise.

#### Gate keys emitted

| Gate | Meaning |
|---|---|
| `rerank` | passed normally |
| `rerank_fallback` | passed via degraded ordering |
| `below_threshold` | **abstained**, nothing relevant |
| `no_candidates` | **abstained**, nothing retrieved |
| `embedding_error` | **abstained**, could not embed |
| `vault_filtered` | nothing accessible to this user |

These keys are the single most useful debugging signal in the system. Every
refusal carries one, and every answer carries one.

### 14.7 Generation with a citation contract

The generator receives:

- the question,
- the numbered passages `[c1]` … `[cN]`,
- a system prompt stating the contract.

The **citation contract**:

1. Cite with `[cN]` markers inline.
2. Every factual sentence must carry at least one marker.
3. Never state anything the passages do not support.
4. If the passages do not answer it, say so plainly.

Output is capped at **1500 tokens** and streamed.

#### The citation identifier

`c1`, `c2` … are **stable labels**, not positions in a list the client
recomputes. They are assigned before generation and preserved through
verification, so a citation in the text maps to exactly one source in the
response without the client re-deriving order.

### 14.8 Independent verification — the core safety mechanism

A **second, different model** receives the answer and the passages and returns a
verdict per claim.

#### What counts as a claim

Any assertion of fact in the answer that a reader could check. Structural text —
headings, transitional phrases, the refusal sentence itself — is not a claim.

#### Three verdicts

| Verdict | Meaning |
|---|---|
| **supported** | the cited passage entails the claim |
| **unsupported** | the passage contradicts it or does not entail it |
| **uncited** | no marker, or a marker pointing at a nonexistent passage |

#### Pass rule

An answer passes only when **every** claim is supported.

```
pass = (claims exist) AND (unsupported == 0) AND (uncited == 0)
```

**An answer with zero claims fails.** If the verifier produced nothing to check,
"nothing to check" must never be treated as "everything checked out". This is a
subtle but essential guard: the most dangerous failure mode is a verifier that
returns an empty structure and is interpreted as approval.

#### Verification settings

| Setting | Value | Why |
|---|---|---|
| Temperature | **0.0** | determinism; a checker must not be creative |
| Timeout | **30 s** | must clear a slow provider |
| Max output | **8,000 tokens** | must clear a reasoning preamble |
| Retries | **1**, on malformed output only | a truncated reply is worth one retry |

**Timeouts are not retried.** A slow provider fails the same way twice, so a
retry only doubles the user's wait without changing the outcome.

### 14.9 Repair once

If verification fails, the system does **not** immediately abstain. It runs
exactly **one** repair pass:

- The failing claims are identified.
- The generator is asked to rewrite, **dropping or grounding** those claims.
- The repaired answer is verified again.

#### Why exactly once

| Passes | Trade-off |
|---|---|
| 0 | Every minor citation slip becomes a refusal |
| **1** | Recovers most recoverable answers at fixed cost |
| Many | Unbounded latency, and a model chasing a checker drifts |

One repair recovers the common case — a single overreaching sentence — without
turning the pipeline into an unbounded loop.

### 14.10 Final outcomes

| Outcome | Meaning | What the user sees |
|---|---|---|
| `grounded` | passed first time | answer with sources |
| `repaired` | passed after one repair | answer with sources |
| `abstained` | refused | refusal message |

### 14.11 The refusal messages

Three fixed messages, one per supported language. They do not say "error". They
state that the point is not covered by the available materials, and offer a
clearly-labelled unsourced explanation instead. The distinction between sourced
and unsourced is made explicit to the student.

## 15. Failure modes and how each is handled

This table is the operational heart of the system.

| Failure | Detection | Response | User impact |
|---|---|---|---|
| Embedding service down | HTTP error after 3 tries | abstain | refusal |
| Vector dimension wrong | dimension check | ingestion fails | document not indexed |
| No passages retrieved | empty candidate list | abstain | refusal |
| Passages irrelevant | score floor | abstain | refusal |
| Generator returns nothing | empty completion | abstain | refusal |
| Generator cites nothing | `uncited` verdict | repair, then abstain | likely refusal |
| Claim overreaches passage | `unsupported` verdict | repair, then abstain | likely refusal |
| Verifier times out | 30 s deadline | abstain | refusal |
| Verifier returns junk | parse failure | retry once, then abstain | refusal |
| Verifier returns empty | zero claims | abstain | refusal |
| Reranker down | request failure | degraded ordering | answer may still succeed |
| Database down | query failure | abstain | refusal |

### The one deliberate asymmetry

A **reranker** failure is tolerated (fallback ordering). Every **verifier**
failure is fatal (abstain).

The reasoning: reranking changes *ordering*, which verification will catch if it
matters. Verification changes *whether we know the answer is true*, and there is
no layer below it. Removing a safety net is not the same as degrading quality.

## 16. Multilingual handling

| Language | Concern | Handling |
|---|---|---|
| French | dropped accents in indexes | accent-insensitive text search |
| English | same documents, alternating | no special handling needed |
| Arabic | refusal message only | fixed message, right-to-left text |

The corpus is French-primary with English documents mixed in. Full-text search
uses a French configuration with accent normalisation, so "ventricule" matches
"ventricule" and "Ventricule" alike.

## 17. Performance characteristics

| Operation | Cost | Notes |
|---|---|---|
| Ingestion | 1 embedding call per 40 children | one-time per document |
| Question embedding | 1 call | small |
| Retrieval | 1 SQL statement | both arms in one transaction |
| Rerank | 1 call, ≤30–40 candidates | bounded |
| Generate | 1 call, ≤1500 tokens | dominates latency |
| Verify | 1–2 calls, ≤8000 tokens | ~2.3 s each |

### Why both retrieval arms share one statement

The two arms are fused in a single database query for three reasons:

1. The distance-search tuning parameter only takes effect inside a transaction.
2. One statement is one transaction, so tuning always applies.
3. One round trip instead of three reduces latency and connection pressure.

## 18. Configuration reference

| Setting | Default | Effect |
|---|---|---|
| Fusion constant | 60 | softening in rank fusion |
| Candidates per arm | 60 | how many each arm retrieves |
| Final candidates | 30 | after fusion, top-K |
| Max candidates to rerank | 40 | cost bound |
| Rerank passage truncation | 1200 chars | cost bound |
| Rerank timeout (dedicated) | 6 s | failover trigger |
| Main relevance floor (0–1) | 0.20 | evidence threshold |
| Rescue floor (0–1) | 0.10 | last-resort single passage |
| Main relevance floor (0–10) | 3.0 | chat-judging path |
| Rescue floor (0–10) | 2.0 | chat-judging path |
| Parent merge threshold | 400 words | below this, merge |
| Parent ceiling | 700 words | hard cap |
| Child target | 150 words | window size |
| Child overlap | 25 words | boundary protection |
| Child ceiling | 200 words | hard cap |
| Embedding batch | 40 | throughput |
| Embedding attempts | 3 | retry budget |
| Embedding timeout | 30 s | per attempt |
| Generation output cap | 1500 tokens | latency bound |
| Verification output cap | 8000 tokens | reasoning headroom |
| Verification timeout | 30 s | cold-start headroom |
| Verification temperature | 0.0 | determinism |
| Auto-retrieval minimum | 12 chars | skip threshold |

## 19. Lessons for a new implementation

Ordered by how much pain each one saves.

### 19.1 Never let a reasoning model be the verifier

Measured: 3,000–6,000 reasoning tokens, 9–35 s, and frequent truncation on a
task that needs ~70 tokens and 2.3 s. Use a small non-reasoning model.

### 19.2 Carry the score scale explicitly

Two reranking paths produce 0–1 and 0–10. Attaching a scale label to every score
prevents the single most damaging configuration bug in this system.

### 19.3 Empty verification must never mean approval

Define `pass` to require at least one claim. A verifier returning `{}` must
abstain, not succeed. This one condition is worth more than any prompt tuning.

### 19.4 Do not retry timeouts

A slow provider fails identically twice. Retrying doubles latency and changes
nothing.

### 19.5 Report refusal through a machine-readable signal

The strongest real-world finding in this project: the model refused correctly in
prose ("this does not appear in the material"), but the system still reported an
answer, because only the empty-abstain envelope set the abstained flag.

**Consequence:** any client, dashboard or evaluation harness cannot distinguish
"answered from sources" from "explained it could not answer". Both look like an
answer.

**Fix to adopt:** classify the generator's output. If the answer is a refusal in
prose, set the abstained flag and attach a reason. Do this in the pipeline, not
in the client.

### 19.6 Keep ingestion atomic

Half-indexed documents return partial, and therefore misleading, evidence. One
transaction, status flip last.

### 19.7 Make duplicates free

Hash extracted text and copy chunks on a match. Re-uploads are common and
embedding is the expensive step.

### 19.8 Test data must clean up after itself

Two test suites in this project poisoned a live database:

| Bug | Effect |
|---|---|
| A test pinned fake model ids into the shared config table | every real request resolved to a nonexistent model |
| A test leaked rows on panic | every later run failed too |

Both are invisible until production breaks. Snapshot and restore shared state;
make tests self-cleaning and idempotent.

### 19.9 Separate the generator and verifier models

Independence is not just about configuration. A model is far less likely to
confirm its own error. Using two different families is a genuine safety property.

### 19.10 Emit a trace per request

Store outcome, gate, scores, cited chunks and latency. Without this you cannot
answer "why did it refuse?" — and you will be asked.

## 20. Minimal build order

If rebuilding, this order produces a working system at every step.

| Step | Build | You can demonstrate |
|---|---|---|
| 1 | Schema: document, parent, child | records exist |
| 2 | Ingestion: parse, split, embed | searchable vectors |
| 3 | Vector search only | semantic matching |
| 4 | Add keyword search | exact identifiers |
| 5 | Add rank fusion | merged ranking |
| 6 | Add reranker | accurate ordering |
| 7 | Add abstain gate | refusals |
| 8 | Add generation with citations | sourced answers |
| 9 | Add verification | **zero-hallucination** |
| 10 | Add repair pass | fewer refusals |
| 11 | Add traces | auditable answers |

Steps 1–7 are a competent classic RAG system. Step 9 is the one that earns the
zero-hallucination claim.

## 21. Testing strategy

| Layer | Test type | Asserts |
|---|---|---|
| Parsing | unit | heading nesting, sibling vs child |
| Chunking | unit | merge rules, overlap, boundaries |
| Fusion | unit | exact scores against worked examples |
| Gate | unit | scale selection, rescue behaviour |
| Verification | unit | empty claims never pass |
| Verification | integration | realistic prompt fits the token budget |
| Pipeline | end-to-end | grounded, repaired, abstained outcomes |
| Regression | golden set | Recall@5 and MRR do not drop |

### Property tests worth writing

| Property | Why |
|---|---|
| Same input → identical chunks | chunking must be deterministic |
| Every child's path is under its parent's | prevents orphaned citations |
| Every golden answer's keyword is in its expected document | keeps the dataset honest |
| Every adversarial query's identifier is absent from the corpus | keeps traps real |
| An empty verification result never passes | the core safety invariant |

## 22. Glossary

| Term | Meaning |
|---|---|
| **Embedding** | a fixed-length numeric vector representing text meaning |
| **Vector search** | finding passages whose vectors are nearest the question |
| **Lexical / keyword search** | finding passages sharing exact tokens |
| **RRF** | Reciprocal Rank Fusion — merging ranked lists by rank |
| **Cross-encoder** | a model reading question and passage together, scoring jointly |
| **Reranking** | reordering candidates with a stronger, slower model |
| **Parent chunk** | the larger passage given to the generator |
| **Child chunk** | the smaller window that gets embedded and matched |
| **Gate** | the layer that decides evidence-versus-refusal |
| **Verifier** | the independent model that checks each claim |
| **Grounding** | the guarantee that an answer follows from retrieved evidence |
| **Abstention** | deliberately refusing to answer |
| **Fail closed** | on any doubt or failure, refuse rather than guess |
| **Citation contract** | the rule that every claim carries a `[cN]` source marker |
| **Scale label** | explicit 0–1 or 0–10 marker on a relevance score |

---

## Summary

The system is four safety layers stacked on a classic retrieval pipeline.

| Layer | Guarantee it provides |
|---|---|
| Retrieval | the evidence is *relevant* |
| Citation contract | the answer is *traceable* |
| Verification | the answer is *supported* |
| Fail-closed plumbing | the guarantee *holds even when parts break* |

Any one layer can refuse on its own. No single failure opens the system.

That is what makes the zero-hallucination claim defensible rather than
aspirational — and it is the property worth preserving above any individual
model choice.
