# PRISM RAG

**Precision Retrieval with Intelligent Source Matching**

PRISM is a production-grade RAG (Retrieval-Augmented Generation) architecture designed for domains where retrieval accuracy and answer honesty are critical. It combines three layered patterns - Hybrid Retrieval, Corrective RAG, and Parent-Child Chunking - into a unified pipeline.

---

## Why PRISM

Most RAG pipelines fail not because the language model is weak, but because the retrieval layer is imprecise. A naive vector search returns semantically similar chunks that may miss exact terminology. A naive keyword search misses conceptual queries. Neither alone validates whether the retrieved content is actually useful before passing it to the model.

PRISM addresses all three failure modes.

---

## System Architecture & Workflow

### Layer 1 - Hybrid Retrieval

Combines dense and sparse retrieval, fused with Reciprocal Rank Fusion (RRF).

- **BM25** handles exact term matching (technical terms, proper nouns, codes)
- **Vector search** handles semantic similarity (concept-level queries)
- **RRF** merges ranked lists without requiring score normalization

### Layer 2 - Corrective RAG

A relevance grader sits between retrieval and generation.

- Each retrieved chunk is scored for relevance to the query
- Chunks below a confidence threshold are discarded
- If no chunks pass the gate, the system returns a structured "source not found" response rather than generating a weak or hallucinated answer
- Grading runs on child chunks *before* parent expansion, so nothing is truncated and only surviving chunks trigger a parent fetch
- Three distinct honesty flags reach the caller: `source_found` (a graded source backs this), `graded` (the gate actually ran), `degraded` (the pipeline was impaired). Collapsing these into one boolean makes "the corpus lacks an answer" indistinguishable from "retrieval is broken"

### Layer 3 - Parent-Child Chunking

Decouples retrieval granularity from generation context.

- **Child chunks** (small, precise) are embedded and indexed for retrieval
- **Parent chunks** (full sections) are stored separately and fetched when a child chunk matches
- The LLM receives the full parent context, not just the matched fragment

### Layer 4 - RAG-Fusion (opt-in)

Generalizes the fusion step from two ranked lists to 2N.

- One deterministic LLM call expands the query into N alternative phrasings, cached 24h
- Every variant runs both retrieval legs; all 2N lists go through the same RRF
- A document that surfaces across several phrasings accumulates score from each, so agreement between variants becomes evidence of relevance
- Off by default (`n_variants=1`). Cost scales linearly, so turn it on only where evaluation shows it pays

### Layer 5 - Agentic Loop (adaptive)

Handles questions that need more than one lookup.

- **Adaptive routing** sends the simple majority of queries down the static path untouched; the loop is reserved for genuinely multi-step questions. A free heuristic classifies most queries, so the common case costs nothing extra
- **Decomposition** splits a complex query into up to 3 independent sub-questions, retrieved concurrently. More predictable and more evaluable than open-ended iteration, and it parallelizes
- **Hard caps enforced in the orchestrator**, not in a prompt: 2 iterations, 6 total retrievals. Two iterations capture ~95% of the achievable gain; deeper loops add latency and cost without measurable benefit
- **Failure-aware retries**: a `degraded` retrieval is an infrastructure problem that reformulation cannot fix, so the loop does not waste budget retrying it
- Reports `unresolved` sub-questions so a partial answer can say what it could not find

---

## Stack Compatibility

PRISM is stack-agnostic at the retrieval layer. The reference implementation uses:

| Component | Technology |
|---|---|
| Vector + BM25 Search | MongoDB Atlas (native hybrid search) |
| Embedding Model | Any, set via `RAG_EMBED_MODEL` |
| Utility LLM | Any, set via `RAG_UTILITY_MODEL` |
| Provider | OpenRouter (OpenAI-compatible) |
| Backend | FastAPI |
| Cache | Redis |

No model id is hardcoded anywhere in the package. Every embedding and LLM call
resolves its model from those two settings at call time, so swapping model or
provider is a configuration change, never a code change. When a setting is
absent the affected feature degrades and reports it - retrieval drops to
BM25-only, the relevance gate stops running and marks context `graded=False` -
rather than falling back to some default the deployment never chose.

---

## Pipeline Flow

```
User Query
    |
    v
[Adaptive Router] - heuristic first, LLM only when ambiguous
    |
    +-- simple -----------------------------+
    |                                       |
    v complex                               |
[Decompose] - up to 3 sub-questions         |
    |                                       |
    +---------------------------------------+
    |
    v   (per query / sub-question)
[Query Expansion] - N phrasings, deterministic + cached   (opt-in)
    |
    v
[Hybrid Retrieval] - BM25 + Vector, per variant
    |
    v
[RRF Fusion] - all 2N ranked lists, k=60
    |
    v
[Corrective Gate] - relevance scoring per child chunk
    |
   / \
  /   \
Pass  Fail → reformulate + retry once (complex route only)
  |          └→ still nothing: source_found=False, listed in `unresolved`
  v
[Parent Fetch] - retrieve full parent section
  |
  v
[Merge] - round-robin across sub-questions, deduplicated
  |
  v
[LLM Generation] - grounded answer + explicit gaps
```

Retrieval calls are capped at 6 per query and iterations at 2, enforced in the
orchestrator rather than requested of a model.

---

## Terminal Console

`tui/` is an interactive console for configuring, loading and querying PRISM
without a host application. It supplies its own `app.*` shim, so the retrieval
stack runs standalone against MongoDB and OpenRouter.

```bash
pip install motor beanie pydantic pypdf httpx redis textual
python -m tui
```

It launches a full-screen interface with three panes - **Chat**, **Library**
(modules and documents) and **Config**. `F5` connects, `Ctrl+R` refreshes,
`Ctrl+L` clears the transcript, `Ctrl+Q` quits. Selecting a row in the modules
table makes that module active.

Without `textual` installed it falls back to a command REPL, which is also what
`--repl` forces. Both front-ends drive the same `PrismCore`, so the fallback
changes the presentation and not the capability - useful over a dumb terminal,
in CI, or when piping a transcript to a file.

REPL commands:

```
/set openrouter_api_key sk-or-...     configure (stored in ~/.prism/config.json)
/set mongodb_uri mongodb+srv://...
/set embed_model <model id>           ingest and query must agree
/set utility_model <model id>         grader, expansion, agent routing
/set chat_model <model id>            writes the final answer
/connect                              connect and initialise Beanie models

/new Cardiology                       create a knowledge module
/import ./textbook.pdf                ingest a PDF into the active module
/docs                                 ingestion status per document

<just type a question>                retrieve, then answer from context
/set mode agent                       route multi-step questions through the loop
/set n_variants 4                     enable RAG-Fusion
/eval goldens.json                    run the evaluation harness
```

Every answer carries its retrieval diagnostics - retrieval and generation
latency, chunk count, and the `sourced` / `ungraded` / `degraded` flags. In agent
mode it also shows the route taken, each sub-question with its own hit or miss,
and anything left unresolved. Those flags are shown by default rather than
hidden behind a verbose switch: an answer built on ungraded context looks
identical to a good one, which is the confusion this architecture exists to
prevent.

Ingestion and retrieval run in background workers, so a large PDF or an
agent-mode question never freezes the interface.

---

## Evaluation

`rag_eval.py` scores a golden set against any retrieval configuration and prints
them side by side, so architectural choices are decided by measurement rather
than by which one sounds better.

```bash
python rag_eval.py --golden goldens.json --module-id 65f... --configs baseline,fusion,agent
```

Two layers, deliberately separated by cost:

- **Retrieval metrics** - hit-rate@k, MRR, source recall. No LLM calls, no extra
  dependencies, deterministic. Cheap enough to run on every commit.
- **Abstention accuracy** - do `unanswerable` cases actually come back with
  `source_found=False`? No RAGAS metric covers this, and it is the one number
  that measures PRISM's central claim. A change that improves hit-rate while
  destroying abstention accuracy is a regression that hit-rate alone cannot see.
- **Generation metrics** - RAGAS faithfulness, context precision/recall and
  response relevancy, when a generation callback is supplied. Optional:
  `pip install ragas langchain-openai`.

Golden cases match on distinctive phrases copied from the source document rather
than on chunk IDs, so a golden set survives re-ingestion, re-chunking and
embedding-model swaps. See `goldens.example.json` for the schema.

---

## Roadmap

- [x] Hybrid retrieval with RRF
- [x] Corrective relevance grader
- [x] Parent-child chunking
- [x] Agentic loop for multi-step queries
- [x] RAG-Fusion (multi-query variant)
- [x] Evaluation benchmarks (RAGAS integration)

Next, in priority order (see `IMPROVEMENT_PLAN.md`):

- [ ] Cross-encoder reranker to replace the per-chunk LLM grader
- [ ] Citations: page numbers and section titles through to the caller
- [ ] History-aware query rewriting for conversational follow-ups
- [ ] Queue-backed ingestion (ARQ) with retries and a stale-job reaper

---

## Getting Started

```bash
git clone https://github.com/babtix/PRISM_RAG.git
cd PRISM_RAG
pip install -r requirements.txt
```

Configuration is handled via environment variables. Copy `.env.example` to `.env` and fill in your credentials.

---

## License

MIT

---

## Author

Built by [@babtix](https://github.com/babtix) while shipping a SaaS product in a domain where retrieval accuracy is non-negotiable.