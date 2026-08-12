"""
RAG (Retrieval-Augmented Generation) service for MedBot.

Provides hybrid retrieval via:
  1. Query expansion       - RAG-Fusion: N deterministic phrasings (opt-in)
  2. BM25 (Atlas Search)   - precise keyword matching for medical terms
  3. Vector Search         - semantic similarity matching
  4. RRF fusion            - Reciprocal Rank Fusion (k=60) over all 2N ranked lists
  5. Relevance grading     - Corrective RAG: filter irrelevant chunks via Flash model
  6. Parent expansion      - resolve child chunks → parent chunks for richer LLM context

Caching
───────
Context results are cached in Redis (key: ``rag:<module_id>:<query_hash>``, TTL 5 min).
Uses ``get_redis_or_none()`` so it degrades gracefully when Redis is unavailable.

Fallback behaviour
──────────────────
Every degraded path is *reported* rather than disguised as a normal result - see
``RetrievalResult.graded`` and ``.degraded``:

* If the Atlas Search index is absent (M0/M2/M5 shared tiers) BM25 falls back to
  a local regex scan; if the vector index is absent, to an in-memory cosine scan.
* If the query embedding cannot be generated the vector leg is skipped entirely
  and retrieval runs BM25-only.  A zero vector is never substituted -
  ``$vectorSearch`` returns arbitrary nearest neighbours for one, which would
  then enter RRF fusion as if it were a real ranked list.
* If both legs return nothing the recency-sort fallback supplies chunks but
  reports ``source_found=False``: those chunks are query-independent and
  ungraded, so the caller must not present them as a source.
* If the relevance grader fails every chunk passes through (fail-open) and
  ``graded=False`` marks the context as unverified.

Public API
──────────
  retrieve_context(query, module_id, top_k) -> RetrievalResult
  invalidate_module_cache(module_id)        -> int
  build_rag_context(chunks, max_tokens)     -> str    (unchanged)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from beanie import PydanticObjectId
from pymongo import DESCENDING

from app.models.rag import TextEmbedding

logger = logging.getLogger(__name__)

_MAX_CONTEXT_TOKENS = 6_000
_RRF_K = 60              # Standard RRF constant
_CACHE_TTL = 300         # seconds - 5 minutes

# ── Model configuration ──────────────────────────────────────────────────────
#
# No model id is hardcoded anywhere in this package.  Every embedding and LLM
# call resolves its model from application settings at call time, so changing
# provider or model is a configuration change and never a code change.  These
# two functions are the single source of truth for the whole package -
# pdf_pipeline, rag_grader, rag_agent and rag_eval all resolve through them
# rather than reading settings themselves, so the values cannot drift apart.
#
#   RAG_EMBED_MODEL    Embeddings. Used by BOTH ingestion and query, and they
#                      MUST match: vectors written under one model are not
#                      comparable with query vectors from another. Changing it
#                      invalidates the corpus - re-ingest after a change.
#   RAG_UTILITY_MODEL  The cheap instruct model behind the relevance grader,
#                      query-variant generation, and the agent's router and
#                      planner.
#
# When a setting is absent the feature degrades rather than guessing a default:
# no embed model means BM25-only retrieval, no utility model means the relevance
# gate does not run (graded=False) and the agent takes the static route. Every
# one of those paths is already handled, so an unconfigured deployment is
# degraded and honest about it rather than broken.

_EMBED_MODEL_SETTING = "RAG_EMBED_MODEL"
_UTILITY_MODEL_SETTING = "RAG_UTILITY_MODEL"


def _setting(name: str) -> Optional[str]:
    """Read *name* from application settings. None if unset or unavailable."""
    try:
        from app.core.config import settings

        value = getattr(settings, name, None)
        return value.strip() if isinstance(value, str) and value.strip() else None
    except Exception as exc:
        logger.debug("Setting %s unavailable: %s", name, exc)
        return None


def get_embed_model() -> Optional[str]:
    """Embedding model id from settings, or None if unconfigured."""
    return _setting(_EMBED_MODEL_SETTING)


def get_utility_model() -> Optional[str]:
    """Instruct model id for the internal LLM gates, or None if unconfigured."""
    return _setting(_UTILITY_MODEL_SETTING)


def _cache_version() -> str:
    """Cache namespace, derived from the embedding model currently configured.

    Deriving it rather than hardcoding it means switching ``RAG_EMBED_MODEL``
    automatically orphans every entry written under the previous model, instead
    of serving results computed in a vector space that is no longer in use.
    """
    model = get_embed_model() or "unset"
    return "v3-" + hashlib.sha256(model.encode()).hexdigest()[:8]


# ── RAG-Fusion (multi-query) ─────────────────────────────────────────────────

# Hard ceiling on variants.  Each one costs a BM25 + vector search, so cost
# scales linearly; past ~4 the variants start paraphrasing each other and RRF
# just re-ranks the same documents.
_MAX_QUERY_VARIANTS = 4

# Variants depend only on the query text, never on the corpus, so they survive
# ingestion and get a much longer TTL than retrieval results.  The separate key
# prefix also keeps them clear of ``invalidate_module_cache``'s prefix scan.
_VARIANT_CACHE_TTL = 86_400  # 24 hours
_VARIANT_CACHE_PREFIX = "ragvariant"


# ── Result type ──────────────────────────────────────────────────────────────


class RetrievalResult(NamedTuple):
    """Outcome of a retrieval call.

    Replaces the previous ``(chunks, source_found)`` 2-tuple.  Callers that
    unpacked two values must move to attribute access - unpacking a 4-field
    tuple into 2 names raises, which is deliberate: silently dropping the new
    honesty flags is exactly the failure this type exists to prevent.

    chunks
        Parent-chunk texts, in RRF rank order, ready for ``build_rag_context``.
    source_found
        A graded, query-relevant source backs these chunks.  When False the
        caller must tell the model no source was found rather than letting it
        answer as though one were present.
    graded
        The relevance grader ran successfully on every chunk.  False means
        grading was skipped or errored, so ``chunks`` is unverified context.
    degraded
        Retrieval ran on a reduced pipeline (no query embedding, empty search
        legs, or an unhandled failure).  Quality is materially below normal.
    """

    chunks: List[str]
    source_found: bool
    graded: bool = False
    degraded: bool = False


# ── Token estimation ─────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~1 token per 4 characters."""
    return len(text) // 4


# ── Cache helpers ────────────────────────────────────────────────────────────

def _cache_key(
    query: str,
    module_id: Optional[str],
    top_k: int,
    n_variants: int = 1,
) -> str:
    """Deterministic Redis key for one retrieval configuration.

    ``top_k`` and ``n_variants`` are part of the key because both change the
    result: without them a ``top_k=3`` call collides with a ``top_k=20`` call,
    and a fused multi-query call collides with a single-query one.

    ``module_id`` stays the *second* segment so ``invalidate_module_cache`` can
    match a module's entries with a simple ``rag:<module>:*`` prefix scan.
    """
    digest = hashlib.sha256(query.encode()).hexdigest()[:24]
    scope = module_id or "global"
    return f"rag:{scope}:{_cache_version()}:k{top_k}:n{n_variants}:{digest}"


async def _cache_get(
    query: str,
    module_id: Optional[str],
    top_k: int,
    n_variants: int = 1,
) -> Optional[RetrievalResult]:
    """Return the cached RetrievalResult, or None on miss/error."""
    try:
        from app.core.redis import get_redis_or_none
        from app.core.cache import cache_get

        redis = get_redis_or_none()
        if redis is None:
            return None

        raw = await cache_get(redis, _cache_key(query, module_id, top_k, n_variants))
        if raw is None:
            return None

        data = json.loads(raw)
        return RetrievalResult(
            chunks=data["chunks"],
            source_found=data["source_found"],
            graded=data.get("graded", False),
            degraded=data.get("degraded", False),
        )
    except Exception as exc:
        logger.debug("RAG cache read failed (non-critical): %s", exc)
        return None


async def _cache_set(
    query: str,
    module_id: Optional[str],
    top_k: int,
    result: RetrievalResult,
    n_variants: int = 1,
) -> None:
    """Store *result* in Redis. Silently skips on error."""
    try:
        from app.core.redis import get_redis_or_none
        from app.core.cache import cache_set

        redis = get_redis_or_none()
        if redis is None:
            return

        payload = json.dumps(result._asdict())
        await cache_set(
            redis,
            _cache_key(query, module_id, top_k, n_variants),
            payload,
            _CACHE_TTL,
        )
    except Exception as exc:
        logger.debug("RAG cache write failed (non-critical): %s", exc)


async def invalidate_module_cache(module_id: Optional[str]) -> int:
    """Drop every cached retrieval result for *module_id*. Returns the count.

    Call this whenever a module's corpus changes - ingestion, document deletion,
    module deletion.  Without it, queries keep serving pre-change results for the
    remainder of the TTL, which reads as "the upload didn't work".

    Never raises: cache hygiene must not fail a write path.
    """
    try:
        from app.core.redis import get_redis_or_none

        redis = get_redis_or_none()
        if redis is None:
            return 0

        pattern = f"rag:{module_id or 'global'}:*"
        deleted = 0

        async for key in redis.scan_iter(match=pattern, count=500):
            await redis.delete(key)
            deleted += 1

        logger.info("Invalidated %d cached RAG entries for module=%s", deleted, module_id)
        return deleted

    except Exception as exc:
        logger.warning("RAG cache invalidation failed (non-critical): %s", exc)
        return 0


# ── Query embedding ──────────────────────────────────────────────────────────

async def _get_query_embeddings(queries: List[str]) -> Optional[List[List[float]]]:
    """Embed several queries in a **single** API call.

    RAG-Fusion needs one vector per query variant.  The embeddings endpoint
    accepts a list, so N variants cost one request rather than N — the variants
    are known up front, so there is no reason to serialise them.

    Returns ``None`` if the call fails or the response is missing any vector.
    Partial results are refused deliberately: a missing variant would silently
    drop one leg of the fusion, which is much harder to notice than an outright
    failure.
    """
    if not queries:
        return []

    model = get_embed_model()
    if model is None:
        logger.warning(
            "%s is not configured - skipping the vector leg", _EMBED_MODEL_SETTING
        )
        return None

    try:
        from app.core.config import settings
        from app.services.medbot import _get_http_client

        client = _get_http_client()
        response = await client.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "input": queries,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()

        vectors: List[Optional[List[float]]] = [None] * len(queries)
        for item in data.get("data", []):
            idx = item.get("index")
            vector = item.get("embedding")
            if idx is not None and 0 <= idx < len(queries) and vector:
                vectors[idx] = vector

        if any(vector is None for vector in vectors):
            logger.warning(
                "Query embedding response missing %d of %d vectors",
                sum(1 for vector in vectors if vector is None),
                len(queries),
            )
            return None

        return [vector for vector in vectors if vector is not None]

    except Exception as exc:
        logger.warning("Query embedding generation failed: %s", exc)
        return None


async def _get_query_embedding(query: str) -> Optional[List[float]]:
    """Generate a 768-dim embedding for *query* via OpenRouter.

    Returns ``None`` on failure - never a zero vector.  Atlas ``$vectorSearch``
    happily returns nearest neighbours for a zero vector, and those arbitrary
    chunks would then be fused into the ranked list as though they were real
    matches, diluting the BM25 results that were perfectly fine.  The caller
    skips the vector leg instead and runs BM25-only.
    """
    vectors = await _get_query_embeddings([query])
    return vectors[0] if vectors else None


# ── Query variant generation (RAG-Fusion) ────────────────────────────────────

_VARIANT_SYSTEM = (
    "You rewrite a medical search query into alternative phrasings for a "
    "document retrieval system. Produce phrasings that use different "
    "terminology for the same intent - clinical synonyms, the full form of an "
    "abbreviation, the abbreviation of a full form, or a more specific "
    "restatement. Do not answer the question. Do not add commentary. "
    "Return one rewritten query per line, and nothing else."
)


async def _generate_query_variants(query: str, n_variants: int) -> List[str]:
    """Expand *query* into up to *n_variants* phrasings, original included.

    Always returns at least ``[query]`` — variant generation is an optimisation,
    so any failure degrades to plain single-query retrieval rather than raising.

    Determinism matters here: the call runs at ``temperature=0`` and the result
    is cached for 24h.  With a non-deterministic generator the same question
    would produce different variants on every call, so the retrieval cache below
    would never hit and the fusion result would be unstable across identical
    requests — an unpleasant property in a medical tool.
    """
    n_variants = max(1, min(n_variants, _MAX_QUERY_VARIANTS))
    if n_variants == 1:
        return [query]

    model = get_utility_model()
    if model is None:
        logger.debug(
            "%s is not configured - skipping query expansion", _UTILITY_MODEL_SETTING
        )
        return [query]

    digest = hashlib.sha256(query.encode()).hexdigest()[:24]
    cache_key = f"{_VARIANT_CACHE_PREFIX}:{n_variants}:{digest}"

    # ── Cache lookup ─────────────────────────────────────────────────────────
    try:
        from app.core.redis import get_redis_or_none
        from app.core.cache import cache_get

        redis = get_redis_or_none()
        if redis is not None:
            raw = await cache_get(redis, cache_key)
            if raw is not None:
                return json.loads(raw)
    except Exception as exc:
        logger.debug("Variant cache read failed (non-critical): %s", exc)

    # ── Generate ─────────────────────────────────────────────────────────────
    variants = [query]
    try:
        from app.core.config import settings
        from app.services.medbot import _get_http_client

        client = _get_http_client()
        response = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "max_tokens": 200,
                "stream": False,
                "messages": [
                    {"role": "system", "content": _VARIANT_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Write {n_variants - 1} alternative phrasings of "
                            f"this query:\n{query}"
                        ),
                    },
                ],
            },
            timeout=15.0,
        )
        response.raise_for_status()
        content = (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )

        seen = {query.strip().lower()}
        for line in content.splitlines():
            # Strip list markers the model adds despite being told not to
            candidate = line.strip().lstrip("-*0123456789.) ").strip()
            if not candidate or candidate.lower() in seen:
                continue
            seen.add(candidate.lower())
            variants.append(candidate)
            if len(variants) >= n_variants:
                break

    except Exception as exc:
        logger.warning(
            "Query variant generation failed: %s — falling back to single query", exc
        )
        return [query]

    # ── Cache and return ─────────────────────────────────────────────────────
    try:
        from app.core.redis import get_redis_or_none
        from app.core.cache import cache_set

        redis = get_redis_or_none()
        if redis is not None:
            await cache_set(redis, cache_key, json.dumps(variants), _VARIANT_CACHE_TTL)
    except Exception as exc:
        logger.debug("Variant cache write failed (non-critical): %s", exc)

    logger.debug("RAG-Fusion: %d variants for query='%.60s'", len(variants), query)
    return variants


# ── Index-availability detection ─────────────────────────────────────────────

# Signals that mean "this search index does not exist on this deployment", as
# opposed to a genuine query or connectivity failure.  Matching loosely - the
# previous check accepted any message containing "search" - files real outages
# under "degrading gracefully" and hides them at INFO level.
_MISSING_INDEX_MESSAGES = (
    "index not found",
    "no such index",
    "search index not found",
    "unrecognized pipeline stage name: '$search'",
    "unrecognized pipeline stage name: '$vectorsearch'",
    "atlas search is not enabled",
)

# 27    = IndexNotFound
# 40324 = Unrecognized pipeline stage name (non-Atlas deployment)
_MISSING_INDEX_CODES = {27, 40324}


def _is_missing_index_error(exc: Exception) -> bool:
    """True when *exc* means the search index is absent, not that the query broke.

    Drives the log level on the local-fallback paths: an absent index on a shared
    tier is expected and belongs at INFO; anything else is a real failure that
    must stay visible.
    """
    if getattr(exc, "code", None) in _MISSING_INDEX_CODES:
        return True

    message = str(exc).lower()
    return any(signal in message for signal in _MISSING_INDEX_MESSAGES)


# ── BM25 (Atlas Search) retrieval ────────────────────────────────────────────

async def _bm25_search(
    query: str,
    module_id: Optional[str],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Full-text BM25 search via Atlas Search on the ``text`` field.

    Only searches child chunks (embeddings exist and are more precisely scoped).
    Degrades gracefully to an empty list if the Atlas Search index does not
    exist (shared cluster tiers M0/M2/M5).

    Returns a list of raw dicts with at minimum ``_id``, ``text``,
    ``chunk_index``, ``pdf_id``, and optionally ``parent_chunk_index``.
    """
    compound_must: List[Dict[str, Any]] = [
        {"equals": {"path": "chunk_type", "value": "child"}}
    ]
    if module_id is not None:
        compound_must.append(
            {"equals": {"path": "module_id", "value": PydanticObjectId(module_id)}}
        )

    pipeline: List[Dict[str, Any]] = [
        {
            "$search": {
                "index": "text_search_index",
                "compound": {
                    "must": compound_must,
                    "should": [
                        {
                            "text": {
                                "query": query,
                                "path": "text",
                                "fuzzy": {"maxEdits": 1},
                            }
                        }
                    ],
                    "minimumShouldMatch": 1,
                },
            }
        },
        {"$limit": top_k},
        {
            "$project": {
                "_id": 1,
                "text": 1,
                "chunk_index": 1,
                "chunk_type": 1,
                "parent_chunk_index": 1,
                "pdf_id": 1,
                "module_id": 1,
                "semester_id": 1,
                "lesson_id": 1,
                "score": {"$meta": "searchScore"},
            }
        },
    ]

    try:
        results = await TextEmbedding.aggregate(pipeline).to_list()
        logger.debug("BM25 search returned %d hits", len(results))
        return results
    except Exception as exc:
        if _is_missing_index_error(exc):
            logger.info(
                "Atlas Search index unavailable - falling back to local keyword search: %s",
                exc,
            )
        else:
            logger.warning(
                "BM25 search failed (%s) - falling back to local keyword search: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        return await _local_keyword_search(query, module_id, top_k)


async def _local_keyword_search(
    query: str,
    module_id: Optional[str],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Simple regex keyword search - local fallback when Atlas Search is unavailable.

    Extracts meaningful words (≥ 4 chars) from the query and performs a
    case-insensitive OR regex match on the ``text`` field.  Works on any
    MongoDB instance with no extra indexes required.

    This is a low-precision substitute for BM25 - good enough for local
    development/testing.  On M10+ Atlas, the real ``$search`` BM25 pipeline
    runs instead and this function is never called.
    """
    import re

    # Extract words ≥ 4 chars as search tokens (skip common stopwords)
    _STOPWORDS = {"with", "this", "that", "from", "have", "what", "when", "where", "which"}
    tokens = [
        w for w in re.findall(r"[a-zA-Z]{4,}", query)
        if w.lower() not in _STOPWORDS
    ]
    if not tokens:
        return []

    # Build a single regex that matches ANY of the tokens (case-insensitive)
    pattern = "|".join(re.escape(t) for t in tokens[:8])  # cap at 8 tokens

    filter_query: Dict[str, Any] = {
        "chunk_type": "child",
        "text": {"$regex": pattern, "$options": "i"},
    }
    if module_id is not None:
        filter_query["module_id"] = PydanticObjectId(module_id)

    try:
        docs = await TextEmbedding.find(filter_query).limit(top_k).to_list()
    except Exception as exc:
        logger.warning("Local keyword search also failed: %s", exc)
        return []

    logger.debug("Local keyword search: %d hits for pattern '%s'", len(docs), pattern[:60])

    return [
        {
            "_id": doc.id,
            "text": doc.text,
            "chunk_index": doc.chunk_index,
            "chunk_type": doc.chunk_type,
            "parent_chunk_index": doc.parent_chunk_index,
            "pdf_id": doc.pdf_id,
            "module_id": doc.module_id,
            "semester_id": doc.semester_id,
            "lesson_id": doc.lesson_id,
        }
        for doc in docs
        if doc.text
    ]




# ── Local cosine-similarity fallback (for non-Atlas / M0 environments) ──────

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Pure-Python cosine similarity. No external dependencies."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def _local_vector_search(
    embedding: List[float],
    module_id: Optional[str],
    top_k: int,
) -> List[Dict[str, Any]]:
    """In-memory cosine similarity search - works on any MongoDB (local, M0, M10+).

    Used as an automatic fallback when $vectorSearch is unavailable (no Atlas
    Vector Search index, local development environment, or M0 free cluster).

    Fetches all child-chunk embeddings from MongoDB using a regular ``find``
    query, scores them in Python, and returns the top-*top_k* results in the
    same dict format as the Atlas pipeline so the rest of the pipeline
    (RRF fusion, parent expansion, grading, caching) is unaffected.

    Performance note: this is O(N * D) where N = number of child chunks and
    D = embedding dimension (768).  Fine for local testing with one PDF
    (~50-200 child chunks); not suitable for large production datasets.
    """
    filter_query: Dict[str, Any] = {
        "chunk_type": "child",
        # Only consider docs that actually have an embedding stored
        "embedding.0": {"$exists": True},
    }
    if module_id is not None:
        filter_query["module_id"] = PydanticObjectId(module_id)

    try:
        all_chunks = await TextEmbedding.find(filter_query).to_list()
    except Exception as exc:
        logger.warning("Local vector search: DB fetch failed: %s", exc)
        return []

    if not all_chunks:
        return []

    # Score every chunk and sort descending
    scored = [
        (_cosine_similarity(embedding, chunk.embedding), chunk)
        for chunk in all_chunks
        if chunk.embedding
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)

    top = scored[:top_k]
    logger.debug(
        "Local cosine search: scored %d chunks, returning top %d",
        len(scored),
        len(top),
    )

    return [
        {
            "_id": chunk.id,
            "text": chunk.text,
            "chunk_index": chunk.chunk_index,
            "chunk_type": chunk.chunk_type,
            "parent_chunk_index": chunk.parent_chunk_index,
            "pdf_id": chunk.pdf_id,
            "module_id": chunk.module_id,
            "semester_id": chunk.semester_id,
            "lesson_id": chunk.lesson_id,
        }
        for _score, chunk in top
        if _score > 0.0
    ]


# ── Vector Search retrieval ──────────────────────────────────────────────────

async def _vector_search(
    embedding: List[float],
    module_id: Optional[str],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Semantic similarity search.

    Tries Atlas Vector Search (``$vectorSearch``) first.  If the index is
    unavailable (local MongoDB, M0 free cluster, missing index), automatically
    falls back to ``_local_vector_search`` - an in-memory cosine similarity
    scan.  The fallback produces identical output format so the rest of the
    pipeline (RRF, parent expansion, grading) runs without modification.

    On Atlas M10+: Atlas handles ANN efficiently with the vector index.
    Locally / M0: Python cosine scan runs over all stored child embeddings.

    IMPORTANT: On Atlas, the vector index must declare ``chunk_type`` as a
    filterable field (see ``scripts/update_vector_search_index.py``).
    """
    vector_filter: Dict[str, Any] = {"chunk_type": {"$eq": "child"}}
    if module_id is not None:
        vector_filter["module_id"] = {"$eq": PydanticObjectId(module_id)}

    pipeline: List[Dict[str, Any]] = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": embedding,
                "numCandidates": max(top_k * 10, 100),
                "limit": top_k,
                "filter": vector_filter,
            }
        },
        {
            "$project": {
                "_id": 1,
                "text": 1,
                "chunk_index": 1,
                "chunk_type": 1,
                "parent_chunk_index": 1,
                "pdf_id": 1,
                "module_id": 1,
                "semester_id": 1,
                "lesson_id": 1,
            }
        },
    ]

    try:
        results = await TextEmbedding.aggregate(pipeline).to_list()
        logger.debug("Atlas vector search returned %d hits", len(results))
        return results
    except Exception as exc:
        if _is_missing_index_error(exc):
            logger.info(
                "Atlas Vector Search index unavailable - falling back to local "
                "cosine search: %s",
                exc,
            )
        else:
            logger.warning(
                "$vectorSearch failed (%s) - falling back to local cosine search: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        return await _local_vector_search(embedding, module_id, top_k)




# ── Reciprocal Rank Fusion ───────────────────────────────────────────────────

def _rrf_fuse(
    ranked_lists: Sequence[List[Dict[str, Any]]],
    top_k: int,
    k: int = _RRF_K,
) -> List[Dict[str, Any]]:
    """Fuse any number of ranked lists using Reciprocal Rank Fusion.

    RRF score = Σ  1 / (k + rank)   over every list the document appears in.

    Generalised from the original two-list (BM25 + vector) form so RAG-Fusion can
    feed it 2N lists — N query variants × 2 retrieval legs — through the same
    code path.  A document surfacing in several variants' results accumulates
    score from each, which is precisely the multi-query effect: agreement across
    phrasings is evidence of relevance.

    ``k=60`` is the standard constant and is empirically stable across domains;
    it damps the influence of top ranks enough that one list cannot dominate.

    Returns the top *top_k* deduplicated documents, sorted by RRF score desc.
    Documents are identified by their MongoDB ``_id``.
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            doc_id = str(doc["_id"])
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            doc_map[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda did: scores[did], reverse=True)[:top_k]
    fused = [doc_map[did] for did in sorted_ids]

    logger.debug(
        "RRF fusion: %d lists (%d docs total) → %d fused (top_k=%d)",
        len(ranked_lists),
        sum(len(ranked) for ranked in ranked_lists),
        len(fused),
        top_k,
    )
    return fused


# ── Parent chunk expansion (batched) ─────────────────────────────────────────

async def _expand_to_parents(
    child_docs: List[Dict[str, Any]],
) -> List[str]:
    """For each child chunk, fetch its parent document text.

    Uses a **single batched query** (``$or`` with all parent references) instead
    of one ``find_one`` per child - eliminates the N+1 round-trip problem.

    Output preserves the RRF rank order of *child_docs* exactly - the text for
    the top-ranked child comes first.  This matters because ``build_rag_context``
    truncates from the tail, so anything that jumps the queue evicts a
    better-scoring chunk.

    Deduplicates parents: when several children share a parent, that parent's
    text appears once, at the position of its highest-ranked child.

    Falls back to the child's own text for any child missing a
    ``parent_chunk_index`` or whose parent document cannot be found.
    """
    if not child_docs:
        return []

    # ── Pass 1: collect the unique parent references to fetch ────────────────
    parent_refs: List[Tuple[Any, int]] = []
    seen_refs: set[str] = set()

    for child in child_docs:
        pdf_id = child.get("pdf_id")
        parent_idx: Optional[int] = child.get("parent_chunk_index")
        if pdf_id is None or parent_idx is None:
            continue
        ref = f"{pdf_id}:{parent_idx}"
        if ref not in seen_refs:
            seen_refs.add(ref)
            parent_refs.append((pdf_id, parent_idx))

    # ── Single batched DB query for all parent docs ──────────────────────────
    parent_text_map: Dict[str, str] = {}

    if parent_refs:
        or_conditions = [
            {
                "pdf_id": pdf_id,
                "chunk_type": "parent",
                "chunk_index": idx,
            }
            for pdf_id, idx in parent_refs
        ]
        try:
            parent_docs = await TextEmbedding.find({"$or": or_conditions}).to_list()
            for doc in parent_docs:
                if doc.text:
                    parent_text_map[f"{doc.pdf_id}:{doc.chunk_index}"] = doc.text
        except Exception as exc:
            logger.warning(
                "Batched parent fetch failed: %s - falling back to child texts", exc
            )

    # ── Pass 2: emit in rank order, deduplicating as we go ───────────────────
    texts: List[str] = []
    emitted: set[str] = set()

    for child in child_docs:
        pdf_id = child.get("pdf_id")
        parent_idx = child.get("parent_chunk_index")
        child_text = child.get("text", "")

        parent_text = (
            parent_text_map.get(f"{pdf_id}:{parent_idx}")
            if pdf_id is not None and parent_idx is not None
            else None
        )

        text = parent_text or child_text
        # Namespaced so a parent reference can never collide with a text prefix
        dedupe_key = (
            f"p:{pdf_id}:{parent_idx}" if parent_text else f"t:{child_text[:64]}"
        )

        if not text or dedupe_key in emitted:
            continue
        emitted.add(dedupe_key)
        texts.append(text)

    logger.debug(
        "Parent expansion: %d child docs → %d unique texts (%d parents fetched)",
        len(child_docs),
        len(texts),
        len(parent_refs),
    )
    return texts


# ── Recency fallback ─────────────────────────────────────────────────────────

async def _recency_fallback(
    module_id: Optional[str],
    top_k: int,
) -> List[str]:
    """Return the most recently stored child chunks as a last-resort fallback.

    WARNING: this degrades MedBot response quality significantly.  It should
    only fire if both BM25 and vector search raise exceptions.
    """
    filter_query: Dict[str, Any] = {"chunk_type": "child"}
    if module_id is not None:
        filter_query["module_id"] = PydanticObjectId(module_id)

    embeddings = (
        await TextEmbedding.find(filter_query)
        .sort([("created_at", DESCENDING)])
        .limit(top_k)
        .to_list()
    )
    return [emb.text for emb in embeddings if emb.text]


# ── Corrective gate ──────────────────────────────────────────────────────────

async def _grade_children(
    query: str,
    child_docs: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Filter fused child docs through the Corrective-RAG relevance grader.

    Grades the *child* text rather than the expanded parent: the child is what
    actually matched retrieval, it fits the grader's input budget without
    truncation, and grading first means only surviving chunks trigger a parent
    fetch.

    Returns ``(kept_docs, graded)``.  ``graded`` is False when the grader was
    unavailable or partially errored - every doc is kept in that case
    (fail-open), but the caller must mark the context unverified.
    """
    texts = [doc.get("text", "") for doc in child_docs]
    if not any(texts):
        return child_docs, False

    model = get_utility_model()
    if model is None:
        logger.warning(
            "%s is not configured - relevance grading skipped, context is "
            "unverified",
            _UTILITY_MODEL_SETTING,
        )
        return child_docs, False

    try:
        from app.core.config import settings
        from app.services.rag_grader import grade_chunks

        grade = await grade_chunks(
            query=query,
            chunks=texts,
            api_key=settings.OPENROUTER_API_KEY,
            model=model,
        )
    except Exception as exc:
        logger.warning("Relevance grader unavailable: %s - keeping all chunks", exc)
        return child_docs, False

    kept = [doc for doc, keep in zip(child_docs, grade.keep) if keep]
    logger.debug(
        "Corrective gate: %d/%d children kept (graded=%s)",
        len(kept),
        len(child_docs),
        grade.graded,
    )
    return kept, grade.graded


# ── Public API ───────────────────────────────────────────────────────────────

async def retrieve_context(
    query: str,
    module_id: Optional[str] = None,
    top_k: int = 5,
    n_variants: int = 1,
) -> RetrievalResult:
    """Retrieve relevant parent-chunk text via hybrid BM25 + vector search.

    Pipeline
    ────────
    1. Check Redis cache - return immediately on hit
    2. Expand the query into ``n_variants`` phrasings (RAG-Fusion; no-op at 1)
    3. Embed every variant in a single batched call; on failure skip the vector
       leg rather than search with a zero vector
    4. Run BM25 + vector search for every variant, all concurrently
    5. Fuse all 2N ranked lists with Reciprocal Rank Fusion (k=60)
    6. Grade the fused *child* chunks (Corrective RAG) and drop the irrelevant
    7. Expand the survivors → parent chunks (single batched DB query)
    8. Store result in Redis cache

    Steps 6 and 7 are in this order deliberately - see ``_grade_children``.

    Parameters
    ──────────
    query      : raw user query string
    module_id  : optional ObjectId string to scope search to one RAG module
    top_k      : number of chunks to carry through fusion into grading
    n_variants : RAG-Fusion breadth.  1 (default) is plain single-query hybrid
                 retrieval.  Higher values trade linear cost - one BM25 and one
                 vector search per variant, plus one small LLM call - for recall
                 on queries whose wording differs from the corpus.  Capped at
                 ``_MAX_QUERY_VARIANTS``.

    Returns
    ───────
    :class:`RetrievalResult`.  Note this is a 4-field NamedTuple, not the old
    ``(chunks, source_found)`` pair - read its fields by name.
    """
    # ── Step 0: cache hit ────────────────────────────────────────────────────
    cached = await _cache_get(query, module_id, top_k, n_variants)
    if cached is not None:
        logger.debug("RAG cache hit for query='%.60s'", query)
        return cached

    try:
        # ── Step 1: query expansion (RAG-Fusion) ─────────────────────────────
        variants = await _generate_query_variants(query, n_variants)

        # ── Step 2: embed every variant in one call ──────────────────────────
        embeddings = await _get_query_embeddings(variants)

        # ── Step 3: every retrieval leg for every variant, concurrently ──────
        # 2N searches in a single gather: N BM25 + N vector.  Fanning out here
        # rather than per-variant keeps latency at roughly one search round trip
        # no matter how many variants were generated.
        search_tasks = [
            _bm25_search(variant, module_id, top_k * 2) for variant in variants
        ]

        if embeddings is None:
            logger.warning(
                "Query embeddings unavailable - running BM25-only retrieval for "
                "query='%.60s'",
                query,
            )
            degraded = True
        else:
            search_tasks.extend(
                _vector_search(embedding, module_id, top_k * 2)
                for embedding in embeddings
            )
            degraded = False

        ranked_lists = await asyncio.gather(*search_tasks)

        # ── Step 4: RRF fusion across every list ─────────────────────────────
        fused = _rrf_fuse(ranked_lists, top_k=top_k)

        if not fused:
            logger.warning(
                "Both BM25 and vector search returned 0 results - using recency fallback"
            )
            fallback_texts = await _recency_fallback(module_id, top_k)
            # source_found stays False: these chunks are the most recently
            # ingested ones, chosen without reference to the query and never
            # graded.  Reporting them as a source would be the single most
            # misleading thing this pipeline could do.
            result = RetrievalResult(
                chunks=fallback_texts,
                source_found=False,
                graded=False,
                degraded=True,
            )
            await _cache_set(query, module_id, top_k, result, n_variants)
            return result

        # ── Step 5: relevance grading (Corrective RAG) on child chunks ───────
        relevant_children, graded = await _grade_children(query, fused)

        if not relevant_children:
            result = RetrievalResult([], False, graded, degraded)
            await _cache_set(query, module_id, top_k, result, n_variants)
            return result

        # ── Step 6: expand surviving children → parents (batched query) ──────
        parent_texts = await _expand_to_parents(relevant_children)

        result = RetrievalResult(
            chunks=parent_texts,
            source_found=bool(parent_texts),
            graded=graded,
            degraded=degraded,
        )

        # ── Step 7: cache and return ─────────────────────────────────────────
        await _cache_set(query, module_id, top_k, result, n_variants)
        return result

    except Exception as exc:
        logger.warning(
            "Hybrid retrieval pipeline failed, falling back to recency sort: %s", exc
        )
        fallback_texts = await _recency_fallback(module_id, top_k)
        return RetrievalResult(
            chunks=fallback_texts,
            source_found=False,
            graded=False,
            degraded=True,
        )


# ── Context builder (unchanged) ───────────────────────────────────────────────

def build_rag_context(chunks: List[str], max_tokens: int = _MAX_CONTEXT_TOKENS) -> str:
    """Join context chunks into a single string, trimming to stay within token limit."""
    if not chunks:
        return "No additional context available."

    selected: List[str] = []
    total = 0

    for chunk in chunks:
        chunk_tokens = _estimate_tokens(chunk)
        if total + chunk_tokens > max_tokens:
            break
        selected.append(chunk)
        total += chunk_tokens

    return "\n---\n".join(selected) if selected else "No additional context available."
