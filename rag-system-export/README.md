# Medosa RAG v2 — Exported Zero-Hallucination RAG System

A **fail-closed, structure-aware Retrieval-Augmented Generation (RAG)** system extracted from MedCore/Medosa, packaged with its Rust implementation, PostgreSQL/`pgvector` migrations, evaluation harnesses, test corpora, and architecture documentation so it can be shared, studied, or integrated into another project.

> **Core Principle:** Every claim in an answer must be traceable to a numbered passage (`[c1]`, `[c2]`, …), an **independent non-reasoning verifier model** checks each claim against its cited passage, and if anything is uncertain or fails, the system **fails closed** (abstains) instead of guessing.

For the full conceptual and architectural deep-dive (including measured benchmarks and lessons learned), see [`RAG_SYSTEM_ARCHITECTURE.md`](./RAG_SYSTEM_ARCHITECTURE.md).

---

## 1. Exported Folder Structure

```text
rag-system-export/
├── README.md                          # This guide (system overview, files, setup, integration)
├── RAG_SYSTEM_ARCHITECTURE.md         # Full end-to-end architecture & design lessons
├── backend/
│   ├── Cargo.toml                     # Reference Rust dependencies (Axum, SQLx, reqwest, aws-sdk-s3, pdf-extract)
│   ├── .env.example                   # Required environment variables (safe placeholders)
│   ├── migrations/
│   │   ├── 20261022000001_init_extensions.sql            # pgvector, pg_trgm, unaccent, french_unaccent FTS config
│   │   ├── 20261022000005_rag_and_vectors.sql            # Legacy v1 RAG tables (reference)
│   │   ├── 20261104000009_rag_embedding_1024.sql         # 1024-dim vector alignment
│   │   ├── 20261106000001_rag_v2.sql                     # Core v2 schema (documents, parent/child chunks, traces)
│   │   ├── 20261107000001_rag_v2_chunk_index_rename.sql  # Idempotent chunk_id -> chunk_index rename
│   │   └── 20261209000001_drop_unused_rag_trgm_index.sql # Drops unused trigram index on child chunks
│   └── src/
│       ├── models/rag.rs              # Request/response DTOs & SQLx row structs
│       ├── routes/rag.rs              # Axum HTTP routes (/documents/ingest, /documents, /search, ...)
│       ├── services/
│       │   ├── rag_v2/
│       │   │   ├── mod.rs             # DocumentFormat, ParentChunk, ChildChunk, SUPPORTED_EXTENSIONS
│       │   │   ├── embedding.rs       # OpenRouter embedding client + pgvector literal formatting
│       │   │   ├── ingestion.rs       # Structure-aware parser (PDF/MD/TXT), chunker, SHA-256 dedup, atomic DB write
│       │   │   ├── retrieval.rs       # Dual vector (HNSW) + FTS (french_unaccent) search with Reciprocal Rank Fusion (RRF)
│       │   │   ├── rerank.rs          # Cohere/OpenRouter rerank API + LLM fallback + explicit RelevanceScale
│       │   │   ├── gate.rs            # AbstainGate (scale-aware score floor)
│       │   │   ├── prompts.rs         # Generation, repair, and verification prompts
│       │   │   ├── verify.rs          # Independent claim-by-claim verifier (fail-closed JSON)
│       │   │   ├── grounding.rs       # Citation parser + generate -> verify -> repair-once -> abstain loop + traces
│       │   │   └── service.rs         # RagV2Pipelines orchestrator & stage traits
│       │   ├── ingestion_service.rs   # Cloudflare R2 S3 upload/download & ingestion concurrency semaphore
│       │   └── rag_service.rs         # Legacy v1 service (provides shared embedding/pgvector helpers)
│       └── tests/
│           └── rag_corpus2_tests.rs   # Unit/integration tests against synthetic stress corpus 2
├── frontend/
│   └── RAGStudioPage.tsx              # Reference React admin UI for managing RAG modules & document uploads
├── eval/                              # Python (uv / PEP 723) evaluation harnesses
│   ├── README.md                      # Usage & metric definitions for the mixed corpus harness
│   ├── run_eval.py                    # v2 /api/v1/rag/search evaluation script
│   ├── mock_llm_relay.py              # Local OpenRouter mock relay for deterministic zero-token testing
│   ├── golden.jsonl / adversarial.jsonl
│   ├── eval.py / baseline.json / report-baseline.md  # Legacy v1 retrieval baseline
│   └── corpus2/                       # Synthetic stress-test evaluation harness (40 golden + 20 adversarial)
│       ├── README.md
│       ├── run_corpus2.py
│       ├── golden.jsonl / adversarial.jsonl
│       ├── report-live-medical-era.md
│       ├── REVIEW-live-medical-era.md
│       └── run-live-medical-era.json
├── test-corpora/
│   ├── 1/                             # 10 French medical Markdown documents
│   └── 2/                             # 10 synthetic non-medical stressor documents (IDs, typos, near-duplicates)
└── docs/
    └── 02_DATABASE_AND_RAG.md         # PostgreSQL schema & RRF SQL reference
```

---

## 2. How the System Works

The system is split into **two independent pipelines**:

### Pipeline A — Structure-Aware Ingestion (`ingestion.rs`)
Runs once when a document (`.pdf`, `.md`, `.markdown`, or `.txt`) is uploaded or reindexed:
1. **Store & Extract**: Uploads/downloads raw bytes from Cloudflare R2 (`ingestion_service.rs`) and extracts text (`pdf-extract` for PDFs, UTF-8 normalization for Markdown/text).
2. **Deduplicate**: Computes a SHA-256 `content_hash` of extracted text to avoid re-embedding byte-identical documents.
3. **Structure-Aware Chunking**:
   - Parses ATX headings (`#`, `##`, `###`, …) to build a `section_path` stack (e.g., `"Cardiologie > Insuffisance cardiaque > Classification"`).
   - **Parent chunks** (`rag_v2_parent_chunks`) preserve coherent sections — this is what the generator LLM reads and cites.
   - **Child chunks** (`rag_v2_child_chunks`) split parents into smaller overlapping windows — this is what gets embedded and searched, while storing verbatim text and `section_path`.
4. **Embed & Index Atomically**: Embeds child chunks into `vector(1024)` vectors via OpenRouter (`qwen/qwen3-embedding-8b`), writes parent + child rows in a single PostgreSQL transaction, and flips `status` to `'ready'` last.

### Pipeline B — Question Answering & Verification (`service.rs`)
Runs on every query (`POST /api/v1/rag/search` or from a chat assistant):
1. **Embed Query** (`embedding.rs`): Converts the question into a 1024-dim vector (with optional asymmetric query instruction).
2. **Hybrid Dual Retrieval + RRF** (`retrieval.rs`): Runs **pgvector HNSW cosine search** and **PostgreSQL full-text search** (`french_unaccent` GIN index) in parallel inside SQL, then merges both ranked lists using **Reciprocal Rank Fusion (RRF)**.
3. **Rerank** (`rerank.rs`): Rescores candidates with a cross-encoder (`cohere/rerank-5-fast` via `/api/v1/rerank`), or falls back to a chat-based LLM relevance judge if `RERANK_MODEL=""`. Every score carries an explicit `RelevanceScale` (`ZeroToOne` vs `ZeroToTen`) so thresholds are never misapplied.
4. **Abstain Gate** (`gate.rs`): Drops candidates below the relevance floor. If nothing survives, the pipeline **abstains immediately** (`abstained: true`, `answer: None`) without calling the generator.
5. **Cited Generation** (`prompts.rs`, `grounding.rs`): The generator LLM (`deepseek/deepseek-v4.1-flash` by default) writes an answer where every factual claim must end with a `[cN]` citation marker mapping to `sources[N-1]`.
6. **Independent Claim-by-Claim Verification** (`verify.rs`): A **separate, non-reasoning verifier model** (`openai/gpt-4.1-mini` by default, temperature `0.0`) splits the answer into atomic claims and checks each against its cited passage (`supported`, `unsupported`, or `uncited`).
   - *Why non-reasoning?* Reasoning models can burn their token budget on hidden thinking tokens and return empty/truncated JSON. A non-reasoning model is fast (~2.3s), cheap, and reliable.
   - *Fail-closed rule:* Empty verification (`0` claims), malformed JSON, or verifier timeouts/errors **never** pass.
7. **Repair Once or Abstain** (`grounding.rs`): If some claims fail verification, the system attempts **one** repair pass removing unsupported claims and re-verifies. If it still fails, the entire answer is dropped and the system returns an abstention.
8. **Traceability**: Every run—answered or refused—records a row in `rag_v2_answer_traces` (`outcome`, `gate`, `cited_chunk_ids`, `top_score`, `latency_ms`).

---

## 3. Database Setup (PostgreSQL 16+)

The RAG v2 schema requires PostgreSQL 16+ with `pgvector` (0.8+), `pg_trgm`, and `unaccent`:

1. Run `backend/migrations/20261022000001_init_extensions.sql` to install extensions, create the `french_unaccent` text search configuration (critical so `"cefotaxime"` matches `"Céfotaxime"`), and define `set_updated_at()`.
2. Run `backend/migrations/20261106000001_rag_v2.sql`, `20261107000001_rag_v2_chunk_index_rename.sql`, and `20261209000001_drop_unused_rag_trgm_index.sql`.

> **Note on foreign keys in `20261106000001_rag_v2.sql`:** In MedCore, `rag_v2_documents` has optional foreign keys to `modules(id)`, `rag_modules(id)`, and `semesters(id)`, and `rag_v2_answer_traces` has an optional FK to `medbot_conversations(id)`. When adapting this schema to a standalone database, either create those parent tables or remove/relax those `REFERENCES ...` clauses.

---

## 4. API Endpoints (`backend/src/routes/rag.rs`)

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `POST` | `/documents/ingest` | Admin | Queue a document (from R2) for background ingestion |
| `GET` | `/documents` | User | List documents (optionally filtered by `module_id`) |
| `GET` | `/documents/{id}` | User | Get document metadata and ingestion status |
| `GET` | `/documents/{id}/status` | User | Alias for document status |
| `POST` | `/documents/{id}/reindex` | Admin | Re-run ingestion for an existing document |
| `POST` | `/search` | User | Run the full RAG v2 search + grounding + verification pipeline |

`POST /search` returns `RagV2SearchResponse`:
```json
{
  "answer": "...",
  "sources": [
    {
      "citation_id": "c1",
      "document_id": "...",
      "document_title": "...",
      "section_path": "Cardiologie > ...",
      "snippet": "..."
    }
  ],
  "abstained": false,
  "gate": "rerank",
  "latency_ms": 4120
}
```

---

## 5. Integrating Into Another Rust Project

The `backend/src/` files were extracted directly from the `medosa-backend` crate. To compile them inside a new or existing Rust/Axum service:

1. **Dependencies**: Merge the relevant crates from `backend/Cargo.toml` (`axum`, `tokio`, `sqlx`, `reqwest`, `aws-sdk-s3`, `pdf-extract`, `serde`, `serde_json`, `uuid`, `chrono`, `sha2`, `hex`, `regex`, `tracing`, `utoipa`).
2. **Host-crate types**: `rag_v2`, `routes/rag.rs`, and `ingestion_service.rs` expect the following symbols from your crate root:
   - `crate::error::AppError`
   - `crate::config::AppConfig` (fields for `openrouter_api_key`, `embedding_model`, `embedding_dims`, `embedding_query_instruction`, `rerank_model`, `rerank_min_score`, `llm_flash_model`, `llm_verifier_model`, `r2_*`)
   - `crate::state::AppState` (holding `db: PgPool`, `http_client: reqwest::Client`, `r2_client: aws_sdk_s3::Client`, `config: AppConfig`)
   - `crate::extractors::auth::{AuthUser, RequireAdmin}` (in `routes/rag.rs`)
   - `crate::services::llm_service::resolve_model` (for DB-first, env-fallback model resolution)
   - Usage/quota hooks in `routes/rag.rs` (`ai_usage_service`, `entitlement_service`, `quota_service`, `vault_service`), which can be removed or replaced with your own middleware.
3. **Configuration**: Copy `backend/.env.example` to `.env` and fill in your `DATABASE_URL`, `OPENROUTER_API_KEY`, and R2 credentials.

---

## 6. Running the Evaluation Harnesses (`eval/` + `test-corpora/`)

The Python evaluation scripts use `uv` (PEP 723 inline dependencies — no manual `pip install` needed):

```powershell
# 1. Offline dataset integrity check (verifies all must_contain keywords exist in test-corpora/)
uv run eval/run_eval.py --dry-run
uv run eval/corpus2/run_corpus2.py --dry-run

# 2. Live evaluation against a running backend
uv run eval/run_eval.py --label v2
uv run eval/corpus2/run_corpus2.py --api http://127.0.0.1:8000 --label corpus2
```

For zero-cost testing of the retrieval & prompt-injection plumbing, run `eval/mock_llm_relay.py` and point `OPENROUTER_API_URL=http://127.0.0.1:8099` on your backend.
