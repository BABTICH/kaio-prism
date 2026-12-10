# Kaio Prism v2 (Go port)

A complete, runnable Go port of the final Medosa RAG v2 pipeline. It keeps the
zero-hallucination contract of the Rust implementation: an answer is returned
only when every factual sentence carries a citation to a supplied passage and an
independent verifier confirms that passage supports the sentence. Otherwise the
pipeline abstains.

## Architecture

```text
embed query -> retrieve (RRF) -> rerank -> abstain gate
  -> label passages -> generate -> verify -> one repair pass -> re-verify
  -> sources -> one answer trace
```

| Package | Responsibility |
|---|---|
| `internal/models` | Formats, documents, parent/child chunks, citation context, claims, traces, wire types |
| `internal/config` | Environment loading, defaults, PRISM_ aliases |
| `internal/ingest` | Text extraction, structure-aware markdown/paragraph chunking, SHA-256 hash |
| `internal/embedding` | OpenAI-compatible embeddings, retries, query instruction, deterministic hash embedder |
| `internal/retrieval` | RRF k=60 over vector and BM25/Postgres full-text arms, scope filters, parent dedupe |
| `internal/rerank` | Dedicated `/rerank` cross-encoder or strict-JSON chat judge, flagged fallback |
| `internal/gate` | Calibrated abstain thresholds on the 0-10 and 0-1 scales |
| `internal/prompts` | Numbered `[c1]..[cN]` context, citation contract, repair and verifier prompts |
| `internal/verify` | Strict claim verification, fail-closed parsing, unsupported-sentence removal |
| `internal/grounding` | Generate, verify, exactly one repair, re-verify, abstain |
| `internal/store` | Memory and Postgres stores, local and R2 blob storage, schema |
| `internal/service` | Orchestrator, ingestion, citation labels, 480-rune snippets, traces |
| `internal/httpapi` | Exact v2 HTTP routes and JSON wire shapes |
| `cmd/prism-api` | HTTP server |
| `cmd/prism-cli` | `ingest`, `query`, `documents` |

Key design points:

- Parents are coherent document sections. Children are verbatim 900-rune slices
  with a 150-rune overlap and inherit their parent's section path.
- Retrieval fuses ranks, never raw scores:
  `rrf = 1/(60 + vector_rank) + 1/(60 + fts_rank)`.
- The gate reads calibrated reranker relevance: 3.0 on 0-10, 0.20 on 0-1, with a
  scoped top-1 rescue at 2.0 and 0.10.
- Verification failure, timeout, malformed JSON, empty output, an unknown
  verdict, a missing citation, or an unknown citation all fail closed.
- Every run writes exactly one trace, whether answered or refused.

## Requirements

- Go 1.24.1 or newer (built and tested with 1.26.5).
- Postgres 16+ with `pgvector` for the durable backend. Without `DATABASE_URL`
  the server uses a concurrency-safe in-memory store.
- An OpenRouter-compatible provider for real embeddings, generation, reranking
  and verification.

The SQL schema is embedded and applied automatically at startup for Postgres. A
copy is also available at `migrations/0001_rag_v2.sql`.

## Configuration

All original environment names are accepted. Every one also works with a
`PRISM_` prefix, and the prefixed alias wins when both are set.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | empty | Postgres URL; empty selects the memory store |
| `OPENROUTER_API_KEY` | empty | Provider key; required in API embedding mode |
| `OPENROUTER_API_URL` | `https://openrouter.ai/api/v1` | Provider base URL |
| `EMBEDDING_MODEL` | `qwen/qwen3-embedding-8b` | Embedding model |
| `EMBEDDING_DIMS` | `1024` | Vector width, must match the schema |
| `EMBEDDING_QUERY_INSTRUCTION` | empty | Optional `Instruct:` prefix for queries |
| `EMBEDDING_MODE` | `api` | `api` or deterministic `hash` |
| `EMBEDDING_BATCH_SIZE` | `40` | Children per embedding request |
| `RERANK_MODEL` | empty | Dedicated rerank model; empty uses the chat judge |
| `RERANK_MIN_SCORE` | `0.35` | Kept for configuration parity |
| `LLM_FLASH_MODEL` | `deepseek/deepseek-v4.1-flash` | Generator model |
| `LLM_PRO_MODEL` | `anthropic/claude-haiku-4.5` | Reserved for callers |
| `LLM_VERIFIER_MODEL` | `openai/gpt-4.1-mini` | Separate verifier model |
| `FRONTEND_URL` | `http://localhost:5173` | HTTP-Referer header |
| `PORT` | `8080` | HTTP listen port |
| `REQUEST_TIMEOUT_SECONDS` | `90` | Provider request budget |
| `STORAGE_ROOT` | `./data/documents` | Local blob root |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME` | empty | Enables the R2 S3 client |
| `R2_PUBLIC_URL` | empty | Public object URL prefix |

Copy `.env.example` and export the values. The server does not load `.env`
itself; use your shell, Docker, or a process manager.

## Run

```powershell
cd prism_go
$env:DATABASE_URL = "postgres://postgres:postgres@localhost:5432/medcore"
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
go run ./cmd/prism-api
```

Without `DATABASE_URL`, the process starts with the memory store. That is useful
for a single-process demo but not for a CLI command that runs in a second
process: use Postgres when ingesting and querying across invocations.

### CLI

```powershell
go run ./cmd/prism-cli ingest "..\rag test\01-cardiologie.md" --title "Cardiologie"
go run ./cmd/prism-cli query "Quelle est la fonction du ventricule gauche ?" --limit 5
go run ./cmd/prism-cli documents
```

The CLI prints JSON. Add `--module-id`, `--rag-module-id`, or `--document-id` to
scope a query.

## HTTP API

### Search

```http
POST /api/v1/rag/search
Content-Type: application/json

{
  "query": "Quelle est la fonction du ventricule gauche ?",
  "module_id": null,
  "rag_module_id": null,
  "document_id": null,
  "limit": 5
}
```

The response has exactly five fields:

```json
{
  "answer": "Le ventricule gauche ejecte le sang dans l'aorte [c1].",
  "sources": [
    {
      "citation_id": "c1",
      "document_id": "018f...",
      "document_title": "Cardiologie",
      "section_path": "Cardiologie > Ventricule gauche",
      "snippet": "Le ventricule gauche ejecte le sang dans l'aorte."
    }
  ],
  "abstained": false,
  "gate": "rerank",
  "latency_ms": 412
}
```

On an abstention `answer` is `null`, `sources` is `[]`, `abstained` is `true`,
and `gate` names the refusal (`no_candidates`, `below_threshold`,
`embedding_error`, `rerank_fallback`, `citation_check`, `verification_failed`,
`verifier_unavailable`, `no_passages`, `generator_failed`, `empty_answer`).

An empty query returns `400` with `{"error":"query must not be empty"}`.

### Documents

```http
POST /api/v1/rag/documents/ingest
Content-Type: application/json

{"title":"Cardiologie","filename":"01-cardiologie.md","content":"# Cardiologie\n\nTexte..."}
```

`POST /api/v1/rag/documents/ingest` also accepts `multipart/form-data` with a
`file` field and optional `title`, `filename`, `module_id`, `rag_module_id`, and
`semester_id` form fields.

```http
GET  /api/v1/rag/documents
GET  /api/v1/rag/documents/{id}
GET  /api/v1/rag/documents/{id}/status
POST /api/v1/rag/documents/{id}/reindex
```

`reindex` re-reads the stored blob and replaces all chunks in a transaction.

## Test and build

```powershell
cd prism_go
go build ./...
go test ./...
go vet ./...
go test -race ./internal/store ./internal/retrieval ./internal/service
```

Tests use no external network and no database. They cover format detection,
chunk paths and overlap, RRF ordering, scope filtering and parent dedupe, both
gate scales, rerank JSON parsing and fallback, verifier fail-closed behaviour,
grounding repair and abstention, service answer/refusal paths with traces, and
the exact HTTP wire shape including the empty-query `400`.

## Known limits

- `EMBEDDING_MODE=hash` is deterministic and offline but is not a semantic
  embedder; it exists for tests and demos.
- PDF text extraction uses a pure-Go extractor and is best-effort on complex
  layout-heavy PDFs.
- The Python evaluation harness under `rag-system-export/eval` is not ported; it
  can still call this service through `POST /api/v1/rag/search`.
- The memory store is process-local. Reindex requires a stored blob, so use the
  local blob store or R2 when reindexing matters.
