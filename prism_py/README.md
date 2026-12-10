# Kaio Prism v2 (Python port)

A complete Python port of the Medosa RAG v2 pipeline: structure-aware chunking,
hybrid retrieval with Reciprocal Rank Fusion, calibrated reranking, an abstain
gate, and grounded generation with an independent claim verifier.

The central invariant is that an answer is returned only when every factual
sentence carries a citation to a passage that was actually retrieved and an
independent verifier confirms that passage supports the claim. If verification
cannot finish, the pipeline refuses instead of guessing.

## Architecture

```text
ingest
  format detect -> extract text -> structure-aware chunking
  -> parent chunks (coherent sections) + child chunks (about 900 chars, 150 overlap)
  -> embed children -> replace chunks atomically -> mark ready

search
  embed query -> retrieve (cosine + BM25 fused with RRF k=60)
  -> rerank (dedicated cross-encoder, or strict-JSON chat judge)
  -> abstain gate (calibrated floors, scoped top-1 rescue)
  -> label passages c1..cN -> generate -> independent verify
  -> at most one repair pass -> re-verify -> answer or abstain
  -> write exactly one answer trace
```

Modules:

| Module | Responsibility |
|---|---|
| `prism/formats.py` | PDF / Markdown / plain-text detection and display titles |
| `prism/chunking.py` | Heading stack, section paths, parent/child slicing, SHA-256 hash |
| `prism/embedding.py` | OpenAI-compatible embeddings, retries, dimension checks, `HashEmbedder` |
| `prism/retrieval.py` | In-memory cosine + BM25 RRF, pgvector + full-text Postgres retriever |
| `prism/rerank.py` | Dedicated rerank endpoint or chat judge, tolerant JSON, fallback |
| `prism/gate.py` | Relevance floors on 0-10 and 0-1, rescue, stable slugs |
| `prism/prompts.py` | Context rendering, citation contract, repair and verifier prompts |
| `prism/verify.py` | Strict claim JSON, fail-closed parsing, unsupported-sentence stripping |
| `prism/grounding.py` | Generate, verify, one repair, abstain state machine |
| `prism/service.py` | Orchestration, ingestion, traces, source labels |
| `prism/storage.py` | In-memory and Postgres stores, local and R2 object stores |
| `prism/api.py` | FastAPI routes |
| `prism/cli.py` | `python -m prism` commands |

## Install

Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# optional editable install
.\.venv\Scripts\python.exe -m pip install -e .
```

The core pipeline needs `httpx`. The API needs `fastapi` and `uvicorn`.
`psycopg[binary]` is needed only for PostgreSQL, `boto3` only for R2, and
`pypdf` only for PDF ingestion. The last three are imported lazily, so an
offline in-memory deployment stays light.

## Configuration

Copy `.env.example` and set values in the process environment. Every setting
also accepts a `PRISM_` prefix, and the prefixed alias wins:
`PRISM_OPENROUTER_API_KEY`, `PRISM_EMBEDDING_MODE`, and so on.

Key variables:

| Variable | Meaning |
|---|---|
| `DATABASE_URL` | PostgreSQL URL for `PostgresStore` and `PostgresRetriever` |
| `PRISM_STORE_BACKEND` | `memory` (default) or `postgres` |
| `OPENROUTER_API_KEY` | Bearer key for embeddings, generation, reranking, verification |
| `OPENROUTER_API_URL` | Base URL override, default `https://openrouter.ai/api/v1` |
| `EMBEDDING_MODE` | `openai` (default) or `hash` for deterministic offline vectors |
| `EMBEDDING_MODEL` | Default `qwen/qwen3-embedding-8b` |
| `EMBEDDING_DIMS` | Default `1024`; every returned vector is checked |
| `EMBEDDING_QUERY_INSTRUCTION` | Optional instruction prefix for query embeddings |
| `RERANK_MODEL` | Dedicated cross-encoder model; empty string selects the chat judge |
| `LLM_FLASH_MODEL` | Generation and chat-judge model |
| `LLM_VERIFIER_MODEL` | Separate verifier model |
| `PRISM_OBJECT_STORE` | `local` (default) or `r2` |
| `PRISM_STORAGE_ROOT` | Local object-store root, default `.prism-data` |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME` | R2 settings |

Missing `OPENROUTER_API_KEY` in `openai` embedding mode raises a typed
configuration error; it never silently degrades to a fake embedding.

## Run the API

```powershell
$env:EMBEDDING_MODE = "hash"   # optional offline demo
.\.venv\Scripts\python.exe -m uvicorn prism.api:app --reload --port 8000
```

The module-level `app` is built from `Config.from_env()`. Tests can inject a
service with `create_app(service)`.

## API examples

Ingest Markdown, text, or base64 PDF content:

```powershell
curl -X POST http://127.0.0.1:8000/api/v1/rag/documents/ingest `
  -H "Content-Type: application/json" `
  -d '{"filename":"01-cardio.md","title":"Cardiologie","content":"# Cardiologie\nLe ventricule gauche a une paroi epaisse."}'
```

Raw body upload also works:

```powershell
curl -X POST "http://127.0.0.1:8000/api/v1/rag/documents/ingest?filename=notes.txt&title=Notes" `
  --data-binary "@notes.txt"
```

Search:

```powershell
curl -X POST http://127.0.0.1:8000/api/v1/rag/search `
  -H "Content-Type: application/json" `
  -d '{"query":"ventricule gauche","limit":5}'
```

Response:

```json
{
  "answer": "Le ventricule gauche a une paroi epaisse [c1].",
  "sources": [
    {
      "citation_id": "c1",
      "document_id": "5f0c...",
      "document_title": "Cardiologie",
      "section_path": "Cardiologie",
      "snippet": "Le ventricule gauche a une paroi epaisse."
    }
  ],
  "abstained": false,
  "gate": "rerank",
  "latency_ms": 41
}
```

An empty query returns HTTP 400. If the gate or verification refuses, `answer`
is `null`, `abstained` is `true`, and `gate` names the reason, for example
`below_threshold`, `rerank_fallback`, `no_candidates`, `verification_failed`,
or `verifier_unavailable`.

Other routes:

```text
GET  /api/v1/rag/documents
GET  /api/v1/rag/documents/{id}
GET  /api/v1/rag/documents/{id}/status
POST /api/v1/rag/documents/{id}/reindex
```

## CLI

```powershell
python -m prism ingest notes.md --title "Cardiologie"
python -m prism query "Quelle est la fonction du ventricule gauche ?" --limit 5
python -m prism documents
```

The CLI prints JSON. With the default `memory` store, ingestion and query must
run against the same process; use `PRISM_STORE_BACKEND=postgres` for durable
data across CLI invocations.

## PostgreSQL

The store and retriever use the `rag_v2_documents`, `rag_v2_parent_chunks`,
`rag_v2_child_chunks`, and `rag_v2_answer_traces` tables from the reference
migration. The child embedding column is `vector(1024)` and the generated
`search_vector` uses the `french_unaccent` configuration. If that configuration
is unavailable, `PostgresRetriever` falls back to vector-only retrieval and
sets `lexical_degraded`.

This port ships a standalone schema under `migrations/`. It mirrors the Rust
migration, keeps `chunk_index` as the final column name, and omits foreign keys
to application tables (`modules`, `rag_modules`, `semesters`, and
`medbot_conversations`) so it can run against its own database.

```powershell
psql "$env:DATABASE_URL" -f migrations/0001_extensions.sql
psql "$env:DATABASE_URL" -f migrations/0002_rag_v2.sql
$env:PRISM_STORE_BACKEND = "postgres"
```

## Tests

No network and no external database are required.

```powershell
Set-Location prism_py
.\.venv\Scripts\python.exe -m pytest -q
```

The suite covers format detection, section paths and child overlap, RRF
ordering, scope filters, both gate scales, rerank JSON tolerance and fallback,
verifier fail-closed behavior, grounding repair and abstention, low-relevance
service abstention, answered citations and labels, the API wire shape, the
empty-query 400, and trace writes.
