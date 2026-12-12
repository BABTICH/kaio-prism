<img width="2706" height="624" alt="Kaio Prism logo" src="https://github.com/user-attachments/assets/0e9e8e9b-b203-4be1-9459-21fe1dc85c6f" />

# Kaio Prism

**Precision Retrieval with Intelligent Source Matching**

Kaio Prism is a fail-closed RAG architecture for domains where a wrong answer is worse than no answer. The reference implementation is Medosa RAG v2, a structure-aware, cited, independently verified pipeline built in Rust and backed by PostgreSQL with pgvector.

Live deployment: <https://kaio-prism.vercel.app/>
Webpage source: `landing/`

---

## Why Kaio Prism

Most RAG pipelines fail at two points. Retrieval returns chunks that are semantically close but miss the exact term, or it misses the concept behind different wording. Then generation passes every retrieved chunk to the model without checking whether the answer is actually supported.

Kaio Prism fixes both sides:

- retrieval runs two independent arms and fuses them
- a reranker rescores every candidate
- an abstain gate refuses before generation when relevance is too low
- every factual sentence must carry a `[cN]` citation
- a separate verifier model checks each claim against its cited passage
- one repair pass may remove unsupported claims; if anything still fails, the answer is dropped

---

## Pipeline

```text
Document
  |
  v
[Structure-aware ingestion]
  headings -> section tree -> parent chunks -> overlapping child chunks
  SHA-256 dedup, embeddings, atomic write, status flips to ready
  |
  v
Query
  |
  v
[Embed query]
  |
  v
[Hybrid retrieval]
  pgvector HNSW cosine  +  PostgreSQL full text (french_unaccent)
  both ranked lists fused with RRF, k=60
  |
  v
[Cross-encoder rerank]
  dedicated rerank model, or an LLM judge, with an explicit score scale
  |
  v
[Abstain gate]
  best score below the floor -> return abstention, never call the generator
  |
  v
[Cited generation]
  numbered passages [c1]..[cN], every factual sentence must cite one
  |
  v
[Independent verification]
  a separate non-reasoning model splits the answer into atomic claims
  and checks each claim against its cited passage
  |
  +-- all supported --> answer
  |
  +-- failures --> one repair pass --> re-verify
                       |
                       +-- clean --> repaired answer
                       +-- still failing --> abstain
```

![image placeholder](image.png)

Every run writes one trace row, answered or refused, with the gate that decided and the latency.

---

## Repository layout

| Path | What it is |
|---|---|
| `rag-system-export/` | The final Rust implementation, PostgreSQL migrations, architecture docs, evaluation harness, and test corpora. |
| `prism_py/` | Python port of the v2 pipeline. FastAPI HTTP API, ingestion, hybrid retrieval, rerank, gate, cited generation, verification, repair, in-memory and PostgreSQL stores. |
| `prism_go/` | Go port of the v2 pipeline. `net/http` API, the same stages, in-memory and PostgreSQL stores, CLI tools. |
| `landing/` | The Kaio Prism webpage. Vite + React. |
| `archive/` | Retired implementations kept for reference. Not wired into anything. |
| `vercel.json` | Vercel build configuration for the landing page. |

---

## Reference implementation

`rag-system-export/` is the source of truth. It contains:

- `backend/src/services/rag_v2/` with one module per stage: `embedding`, `ingestion`, `retrieval`, `rerank`, `gate`, `prompts`, `verify`, `grounding`, and `service`
- `backend/migrations/` for the v2 schema, pgvector, pg_trgm, unaccent, and the `french_unaccent` text search configuration
- `backend/src/routes/rag.rs` for the HTTP surface
- `eval/` for the golden and adversarial evaluation harness against a running API
- `test-corpora/` with a French medical corpus and a synthetic stress corpus

Read `rag-system-export/README.md` for setup and integration details, and `rag-system-export/RAG_SYSTEM_ARCHITECTURE.md` for the full design notes and measured benchmarks.

---

## API surface

All implementations expose the same shape:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/rag/documents/ingest` | Queue a document for ingestion |
| `GET` | `/api/v1/rag/documents` | List documents, optionally by module |
| `GET` | `/api/v1/rag/documents/{id}` | Document metadata and status |
| `GET` | `/api/v1/rag/documents/{id}/status` | Status alias |
| `POST` | `/api/v1/rag/documents/{id}/reindex` | Re-run ingestion |
| `POST` | `/api/v1/rag/search` | Full retrieval, gate, generation, and verification run |

Search response:

```json
{
  "answer": "Le ventricule gauche a une paroi de 10 a 15 mm [c1].",
  "sources": [
    {
      "citation_id": "c1",
      "document_id": "018f0000-0000-7000-8000-000000000001",
      "document_title": "Anatomie Cardiaque",
      "section_path": "Cardiologie > Ventricule gauche",
      "snippet": "La paroi du ventricule gauche mesure 10 a 15 mm."
    }
  ],
  "abstained": false,
  "gate": "rerank",
  "latency_ms": 842
}
```

When the pipeline refuses, `answer` is `null`, `abstained` is `true`, and `gate` names the stage that refused, for example `below_threshold` or `verification_failed`.

---

## Ports

Both ports follow the same stage order and the same wire format. They are independent implementations, not thin wrappers.

### Python

```bash
cd prism_py
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -e .[dev]
python -m pytest -q
python -m prism query "What is the left ventricular wall thickness?"
```

See `prism_py/README.md` for environment variables and API usage.

### Go

```bash
cd prism_go
go build ./...
go test ./...
go run ./cmd/prism-api
go run ./cmd/prism-cli query "What is the left ventricular wall thickness?"
```

See `prism_go/README.md` for environment variables and API usage.

### PostgreSQL

The ports use the same schema as the Rust reference. Apply the migrations in `rag-system-export/backend/migrations/` in order. Without `DATABASE_URL`, both ports fall back to an in-memory store for local exploration and tests.

---

## Evaluation

The harness in `rag-system-export/eval/` measures the two halves of the contract:

- golden questions: recall@5, MRR, answer rate
- adversarial questions: abstain rate and fabricated-answer rate
- optional generation metrics through RAGAS

It expects a running API at `RAG_EVAL_API` and uses `mock_llm_relay.py` for deterministic zero-token runs.

---

## Webpage

```bash
cd landing
npm install
npm run dev
npm run build
npm run lint
```

The page presents the v2 pipeline, the reference stack, the live deployment, and two production deployments: Medosa and Kaioken. Both cards use screenshots captured from the live sites.

---

## License

MIT

---

## Author

Built by [@BABTICH](https://github.com/BABTICH) while shipping a SaaS product in a domain where retrieval accuracy is non-negotiable.
