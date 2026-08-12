# FastAPI Integration & Usage Guide

This guide explains how to integrate and use the PRISM RAG (`rag_sys`) architecture within a FastAPI application. The system was engineered specifically for asynchronous execution in FastAPI, leveraging MongoDB (via Beanie ODM) and Pydantic for data validation.

---

## 1. Architecture Overview

The modules in this repository are designed to drop directly into a standard FastAPI project structure:

- **`rag.py`**: Beanie ODM models (`PDFDocument`, `TextEmbedding`, `RAGModule`).
- **`rag_service.py`**: Core retrieval service (Hybrid Search, RAG-Fusion, RRF, Parent-Child expansion).
- **`rag_grader.py`**: Corrective RAG relevance gate.
- **`rag_agent.py`**: Adaptive router and agentic loop for multi-step queries.
- **`pdf_pipeline.py`**: Document ingestion and chunking pipeline.
- **`rag_studio.py`**: FastAPI `APIRouter` providing full REST endpoints for document management and query testing.
- **`rag_eval.py`**: Offline evaluation harness. Not imported by the request path.

---

## 2. Prerequisites & Database Setup

PRISM RAG uses **Beanie ODM** with MongoDB Atlas. You must initialize Beanie with the RAG models during your FastAPI application startup (typically in the `lifespan` context manager).

### Example `main.py` Setup

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient
from beanie import init_beanie

# Import the RAG models and the studio router
from app.models.rag import PDFDocument, TextEmbedding, RAGModule
from app.routers.rag_studio import router as rag_studio_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize MongoDB Client
    client = AsyncIOMotorClient("mongodb+srv://<username>:<password>@cluster.mongodb.net/medcore?retryWrites=true&w=majority")
    db = client.get_database("medcore")
    
    # 2. Initialize Beanie ODM with PRISM RAG models
    await init_beanie(
        database=db,
        document_models=[PDFDocument, TextEmbedding, RAGModule]
    )
    yield
    # Cleanup logic here if needed

app = FastAPI(lifespan=lifespan, title="MedCore API")

# 3. Include the RAG Studio Router
app.include_router(rag_studio_router, prefix="/api/v1/rag", tags=["RAG Studio"])
```

---

## 3. Using the FastAPI Endpoints (`rag_studio.py`)

Once the router is included in your FastAPI application, the following key REST endpoints are available:

### Module Management
- `GET /api/v1/rag/modules`: List all available knowledge modules/domains.
- `POST /api/v1/rag/modules`: Create a new knowledge module (e.g., Cardiology, Pharmacology).
- `PATCH /api/v1/rag/modules/{module_slug}`: Update module configuration or system prompts.

### Document Ingestion
- `POST /api/v1/rag/modules/{module_slug}/documents`: Upload a PDF document.
  - **Background Processing**: FastAPI `BackgroundTasks` are automatically used to handle PDF text extraction, parent-child chunking, embedding generation, and vector indexing without blocking the HTTP response.
- `GET /api/v1/rag/modules/{module_slug}/documents`: List all documents within a module.
- `DELETE /api/v1/rag/modules/{module_slug}/documents/{doc_id}`: Remove a document and delete its vector embeddings.

### RAG Query Testing
- `POST /api/v1/rag/modules/{module_slug}/search`: Test the RAG retrieval and generation pipeline.
  - Accepts a query and returns the generated answer, retrieved parent chunks, confidence scores, and RRF fusion metrics.

---

## 4. Programmatic Usage in Other Services

You can directly import and utilize `rag_service.py` in your other FastAPI dependencies, background workers, or custom route handlers.

### Executing a RAG Query Programmatically

`retrieve_context` returns **context**, not a finished answer - generation stays
in your application so it can own the system prompt, model choice and streaming.

It returns a `RetrievalResult`, a 4-field `NamedTuple`. Read the fields by name;
unpacking it into two variables raises, which is deliberate - silently discarding
the honesty flags is the failure the type exists to prevent.

```python
from fastapi import APIRouter, HTTPException
from app.services.rag_service import retrieve_context, build_rag_context

custom_router = APIRouter()

@custom_router.post("/ask-medical-question")
async def ask_question(question: str, module_id: str):
    try:
        # Hybrid Search (BM25 + Vector) -> RRF -> Corrective Grader -> Parent Fetch
        result = await retrieve_context(
            query=question,
            module_id=module_id,
            top_k=5,
            # n_variants=4 enables RAG-Fusion: ~4x the search cost for better
            # recall when user wording differs from the corpus. Measure first.
        )

        context = build_rag_context(result.chunks)

        # These three flags must reach your prompt, not just your logs.
        if not result.source_found:
            # Tell the model no source was found. Without this it will answer
            # from training data and the user cannot tell the difference.
            ...
        if not result.graded:
            # The relevance gate did not run; context is unverified.
            ...
        if result.degraded:
            # Retrieval ran on a reduced pipeline. Quality is below normal.
            ...

        return {"context": context, "source_found": result.source_found}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### Multi-Step Questions

For questions needing more than one lookup ("which of X or Y is safer in Z, and
why?"), use the agent. It routes cheap queries straight to the static path, so
it is safe to call for everything - you are not paying the loop's cost on simple
questions.

```python
from app.services.rag_agent import answer_query

result = await answer_query(query=question, module_id=module_id, top_k=5)

# result.route          -> "simple" | "complex"
# result.sub_questions  -> the decomposition actually used
# result.unresolved     -> sub-questions that found no source; pass these to the
#                          model so a partial answer states what is missing
# result.steps          -> full retrieval trace, per sub-question
```

### Evaluating Changes

```bash
python rag_eval.py --golden goldens.json --module-id <id> --configs baseline,fusion,agent
```

Prints hit-rate@k, MRR, source recall, abstention accuracy and p50/p95 latency
per configuration. Build the golden set before tuning any constant - see
`goldens.example.json`.

---

## 5. Environment Configuration

Ensure the following environment variables are set in your `.env` file for the services to function correctly:

```env
MONGODB_URI=mongodb+srv://<username>:<password>@cluster.mongodb.net/medcore?retryWrites=true&w=majority
OPENROUTER_API_KEY=your_openrouter_api_key

# Model selection. No model id is hardcoded anywhere in the package - these two
# settings are the only place models are chosen. Use any OpenRouter model id.
RAG_EMBED_MODEL=<openrouter embedding model id>
RAG_UTILITY_MODEL=<openrouter instruct model id>

# Optional Redis cache for RAG queries
REDIS_URL=redis://localhost:6379/0
```

### `RAG_EMBED_MODEL`

Used by **both** ingestion and query, and they must match - vectors written under
one model are not comparable with query vectors from another, and the mismatch
degrades retrieval silently rather than raising. Both sides resolve through
`rag_service.get_embed_model()` so they cannot drift.

**Changing it invalidates your corpus.** Existing vectors live in the old model's
space and must be re-ingested. The Redis cache namespace is derived from this
value, so cached results from the previous model are orphaned automatically
rather than served against the new one.

If unset: retrieval runs BM25-only and reports `degraded=True`; ingestion fails
the document with a clear message rather than storing unusable vectors.

### `RAG_UTILITY_MODEL`

The cheap instruct model behind the relevance grader, query-variant generation,
and the agent's router and planner. It runs once per chunk in the grader, so
prefer a fast, inexpensive model.

If unset: the relevance gate does not run and `graded=False` propagates, query
expansion becomes a no-op, and the agent takes the static route. The system
degrades to the plain hybrid pipeline and says so - it does not guess a default.

To point everything at a different model, change this one value; no code changes
are needed anywhere.
