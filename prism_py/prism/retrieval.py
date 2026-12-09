"""Hybrid retrieval with true Reciprocal Rank Fusion.

The vector arm ranks child chunks by cosine similarity; the lexical arm ranks
the same set with BM25-style term scoring. The two ranked lists are fused with
``1/(k + rank)`` (k = 60), so neither arm can structurally dominate and no
absolute similarity floor is needed to decide admissibility.
"""

from __future__ import annotations

import math
import re
from typing import Any, Protocol, Sequence

from .config import Config
from .embedding import format_pgvector
from .errors import BadRequestError, RetrievalError
from .formats import display_title
from .models import (
    ChildChunk,
    Document,
    ParentChunk,
    RetrievalResult,
    RetrievalScope,
    RetrievedChunk,
)

RRF_K = 60.0
DEFAULT_TOP_K = 30
MAX_TOP_K = 200
DEFAULT_CANDIDATES_PER_ARM = 60
TS_CONFIG = "french_unaccent"
READY_STATUS = "ready"

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class Retriever(Protocol):
    """Runs fused retrieval over the corpus."""

    async def retrieve(
        self,
        query: str,
        query_vector: Sequence[float],
        scope: RetrievalScope,
        limit: int,
        candidates_per_arm: int = DEFAULT_CANDIDATES_PER_ARM,
    ) -> RetrievalResult:
        """Return fused candidates, best first."""


def rrf_score(vector_rank: int | None, fts_rank: int | None) -> float:
    """Fuse two 1-based ranks; absent or zero ranks contribute nothing."""
    total = 0.0
    if vector_rank is not None and vector_rank > 0:
        total += 1.0 / (RRF_K + float(vector_rank))
    if fts_rank is not None and fts_rank > 0:
        total += 1.0 / (RRF_K + float(fts_rank))
    return total


def sort_chunks(chunks: list[RetrievedChunk]) -> None:
    """Stable order: fused score descending, then child id ascending."""
    chunks.sort(key=lambda chunk: (-chunk.fusion_score, chunk.child_id))


def clamp_top_k(limit: int) -> int:
    """Clamp a caller-supplied result count into 1..200."""
    return max(1, min(MAX_TOP_K, int(limit)))


def has_searchable_tokens(text: str) -> bool:
    """True when the text contains at least one alphanumeric character."""
    return any(character.isalnum() for character in text)


def tokenize(text: str) -> list[str]:
    """Lower-case unicode word tokens, suitable for lexical scoring."""
    return [token.casefold() for token in _TOKEN_RE.findall(text)]


def build_or_tsquery(query: str) -> str | None:
    """Build a frequency-ordered, OR-joined tsquery fallback."""
    frequencies: list[tuple[str, int]] = []
    for raw in _TOKEN_RE.findall(query.casefold()):
        token = raw.strip()
        if len(token) < 2:
            continue
        for index, (existing, count) in enumerate(frequencies):
            if existing == token:
                frequencies[index] = (existing, count + 1)
                break
        else:
            frequencies.append((token, 1))
    frequencies.sort(key=lambda item: -item[1])
    frequencies = frequencies[:12]
    if not frequencies:
        return None
    return " | ".join(f"'{token.replace(chr(39), chr(92) + chr(39))}'" for token, _ in frequencies)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += float(a) * float(b)
        left_norm += float(a) * float(a)
        right_norm += float(b) * float(b)
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def _bm25_scores(query_tokens: Sequence[str], documents: Sequence[Sequence[str]]) -> list[float]:
    """BM25 term scores for every document, without external dependencies."""
    if not documents:
        return []
    k1 = 1.5
    b = 0.75
    count = len(documents)
    lengths = [len(document) for document in documents]
    average = (sum(lengths) / count) if count else 0.0
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    unique_query = list(dict.fromkeys(query_tokens))
    scores: list[float] = []
    for document, length in zip(documents, lengths):
        frequency: dict[str, int] = {}
        for term in document:
            frequency[term] = frequency.get(term, 0) + 1
        score = 0.0
        for term in unique_query:
            appearing = document_frequency.get(term, 0)
            if appearing == 0:
                continue
            idf = math.log((count - appearing + 0.5) / (appearing + 0.5) + 1.0)
            term_frequency = frequency.get(term, 0)
            denominator = term_frequency + k1 * (1.0 - b + b * length / (average or 1.0))
            if denominator:
                score += idf * (term_frequency * (k1 + 1.0)) / denominator
        scores.append(score)
    return scores


class InMemoryRetriever:
    """A dependency-free retriever over an in-memory store.

    It can either read a store on every call (so newly ingested documents are
    immediately searchable) or use a fixed snapshot supplied by tests.
    """

    def __init__(
        self,
        store: Any | None = None,
        documents: Sequence[Document] | None = None,
        parents: Sequence[ParentChunk] | None = None,
        children: Sequence[ChildChunk] | None = None,
    ) -> None:
        self.store = store
        self._documents = list(documents or [])
        self._parents = list(parents or [])
        self._children = list(children or [])

    async def _snapshot(self) -> tuple[list[Document], list[ParentChunk], list[ChildChunk]]:
        if self.store is not None:
            return (
                await self.store.list_documents(),
                await self.store.list_parents(),
                await self.store.list_children(),
            )
        return self._documents, self._parents, self._children

    async def retrieve(
        self,
        query: str,
        query_vector: Sequence[float],
        scope: RetrievalScope,
        limit: int,
        candidates_per_arm: int = DEFAULT_CANDIDATES_PER_ARM,
    ) -> RetrievalResult:
        """Retrieve, fuse, deduplicate by parent, and return the best rows."""
        if not query_vector and not has_searchable_tokens(query):
            raise BadRequestError("Retrieval requires a vector or a searchable query")
        documents, parents, children = await self._snapshot()
        documents_by_id = {document.id: document for document in documents}
        parents_by_id = {parent.id: parent for parent in parents}
        per_arm = max(1, min(MAX_TOP_K * 2, int(candidates_per_arm)))
        top_k = clamp_top_k(limit)

        eligible: list[ChildChunk] = []
        for child in children:
            document = documents_by_id.get(child.document_id)
            if document is None or document.status != READY_STATUS:
                continue
            if scope.document_id and child.document_id != scope.document_id:
                continue
            if scope.rag_module_id and document.rag_module_id != scope.rag_module_id:
                continue
            if scope.module_id and (
                document.module_id != scope.module_id
                and document.rag_module_id != scope.module_id
            ):
                continue
            eligible.append(child)

        if not eligible:
            return RetrievalResult(chunks=[], lexical_degraded=False, candidates_per_arm=per_arm)

        vector_scores: list[float] = []
        for child in eligible:
            vector_scores.append(_cosine(query_vector, child.embedding or []))

        query_tokens = tokenize(query)
        lexical_scores = _bm25_scores(query_tokens, [tokenize(child.text_content) for child in eligible])

        vector_order = sorted(
            (index for index in range(len(eligible)) if vector_scores[index] > 0.0),
            key=lambda index: (-vector_scores[index], eligible[index].id),
        )[:per_arm]
        lexical_order = sorted(
            (index for index in range(len(eligible)) if lexical_scores[index] > 0.0),
            key=lambda index: (-lexical_scores[index], eligible[index].id),
        )[:per_arm]

        vector_rank = {eligible[index].id: position + 1 for position, index in enumerate(vector_order)}
        lexical_rank = {
            eligible[index].id: position + 1 for position, index in enumerate(lexical_order)
        }

        fused: list[RetrievedChunk] = []
        for child in eligible:
            vector_position = vector_rank.get(child.id)
            lexical_position = lexical_rank.get(child.id)
            if vector_position is None and lexical_position is None:
                continue
            parent = parents_by_id.get(child.parent_chunk_id)
            document = documents_by_id.get(child.document_id)
            if parent is None or document is None:
                continue
            fused.append(
                RetrievedChunk(
                    child_id=child.id,
                    parent_chunk_id=child.parent_chunk_id,
                    document_id=child.document_id,
                    document_title=display_title(document.title, document.filename),
                    section_path=child.section_path or parent.section_path,
                    parent_text=parent.text_content,
                    child_text=child.text_content,
                    vector_rank=vector_position,
                    fts_rank=lexical_position,
                    fusion_score=rrf_score(vector_position, lexical_position),
                )
            )

        sort_chunks(fused)
        deduped: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for chunk in fused:
            if chunk.parent_chunk_id in seen_parents:
                continue
            seen_parents.add(chunk.parent_chunk_id)
            deduped.append(chunk)
            if len(deduped) >= top_k:
                break
        return RetrievalResult(chunks=deduped, lexical_degraded=False, candidates_per_arm=per_arm)


RRF_SQL = r"""
WITH filtered AS NOT MATERIALIZED (
    SELECT c.id AS child_id, c.parent_chunk_id, c.document_id, c.embedding,
           c.search_vector, c.text_content, c.section_path
    FROM rag_v2_child_chunks c
    JOIN rag_v2_documents d ON d.id = c.document_id
    WHERE d.status = 'ready'
      AND (%(module_id)s::UUID IS NULL
           OR d.module_id = %(module_id)s::UUID
           OR d.rag_module_id = %(module_id)s::UUID)
      AND (%(rag_module_id)s::UUID IS NULL OR d.rag_module_id = %(rag_module_id)s::UUID)
      AND (%(document_id)s::UUID IS NULL OR d.id = %(document_id)s::UUID)
),
vec AS (
    SELECT f.child_id,
           ROW_NUMBER() OVER (ORDER BY f.embedding <=> %(vector)s::vector, f.child_id) AS rank_vec
    FROM filtered f
    ORDER BY f.embedding <=> %(vector)s::vector, f.child_id
    LIMIT %(per_arm)s
),
fts AS (
    SELECT f.child_id,
           ROW_NUMBER() OVER (
               ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', %(query)s)) DESC,
                        f.child_id
           ) AS rank_fts
    FROM filtered f
    WHERE f.search_vector @@ websearch_to_tsquery('french_unaccent', %(query)s)
    ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', %(query)s)) DESC,
             f.child_id
    LIMIT %(per_arm)s
)
SELECT COALESCE(v.child_id, t.child_id) AS child_id,
       c.parent_chunk_id,
       c.document_id,
       d.title AS document_title,
       d.filename AS document_filename,
       COALESCE(c.section_path, p.section_path) AS section_path,
       p.text_content AS parent_text,
       c.text_content AS child_text,
       v.rank_vec::BIGINT AS vector_rank,
       t.rank_fts::BIGINT AS fts_rank,
       COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8), 0.0::FLOAT8)
         + COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + t.rank_fts::FLOAT8), 0.0::FLOAT8) AS rrf_score
FROM vec v
FULL OUTER JOIN fts t ON t.child_id = v.child_id
JOIN rag_v2_child_chunks c ON c.id = COALESCE(v.child_id, t.child_id)
JOIN rag_v2_parent_chunks p ON p.id = c.parent_chunk_id
JOIN rag_v2_documents d ON d.id = c.document_id
ORDER BY rrf_score DESC, child_id ASC
LIMIT %(limit)s
"""

VECTOR_ONLY_SQL = r"""
WITH vec AS (
    SELECT c.id AS child_id,
           ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(vector)s::vector, c.id) AS rank_vec
    FROM rag_v2_child_chunks c
    JOIN rag_v2_documents d ON d.id = c.document_id
    WHERE d.status = 'ready'
      AND (%(module_id)s::UUID IS NULL
           OR d.module_id = %(module_id)s::UUID
           OR d.rag_module_id = %(module_id)s::UUID)
      AND (%(rag_module_id)s::UUID IS NULL OR d.rag_module_id = %(rag_module_id)s::UUID)
      AND (%(document_id)s::UUID IS NULL OR d.id = %(document_id)s::UUID)
    ORDER BY c.embedding <=> %(vector)s::vector, c.id
    LIMIT %(per_arm)s
)
SELECT v.child_id,
       c.parent_chunk_id,
       c.document_id,
       d.title AS document_title,
       d.filename AS document_filename,
       COALESCE(c.section_path, p.section_path) AS section_path,
       p.text_content AS parent_text,
       c.text_content AS child_text,
       v.rank_vec::BIGINT AS vector_rank,
       NULL::BIGINT AS fts_rank,
       (1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8)) AS rrf_score
FROM vec v
JOIN rag_v2_child_chunks c ON c.id = v.child_id
JOIN rag_v2_parent_chunks p ON p.id = c.parent_chunk_id
JOIN rag_v2_documents d ON d.id = c.document_id
ORDER BY rrf_score DESC, child_id ASC
LIMIT %(limit)s
"""


class PostgresRetriever:
    """pgvector + full-text retrieval using psycopg, imported lazily."""

    def __init__(self, database_url: str, config: Config | None = None) -> None:
        self.database_url = database_url
        self.config = config

    async def _connect(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RetrievalError(
                "psycopg is required for PostgresRetriever; install psycopg[binary]"
            ) from exc
        return await psycopg.AsyncConnection.connect(
            self.database_url,
            row_factory=dict_row,
        )

    def _params(
        self,
        query: str,
        query_vector: Sequence[float],
        scope: RetrievalScope,
        limit: int,
        per_arm: int,
    ) -> dict[str, Any]:
        return {
            "vector": format_pgvector(query_vector),
            "query": query,
            "module_id": scope.module_id,
            "rag_module_id": scope.rag_module_id,
            "document_id": scope.document_id,
            "per_arm": per_arm,
            "limit": limit,
        }

    @staticmethod
    def _rows_to_chunks(rows: Sequence[dict[str, Any]]) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for row in rows:
            parent_id = str(row["parent_chunk_id"])
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            chunks.append(
                RetrievedChunk(
                    child_id=str(row["child_id"]),
                    parent_chunk_id=parent_id,
                    document_id=str(row["document_id"]),
                    document_title=display_title(
                        str(row.get("document_title") or ""),
                        str(row.get("document_filename") or ""),
                    ),
                    section_path=row.get("section_path"),
                    parent_text=str(row.get("parent_text") or ""),
                    child_text=str(row.get("child_text") or ""),
                    vector_rank=(
                        int(row["vector_rank"]) if row.get("vector_rank") is not None else None
                    ),
                    fts_rank=int(row["fts_rank"]) if row.get("fts_rank") is not None else None,
                    fusion_score=float(row.get("rrf_score") or 0.0),
                )
            )
        return chunks

    async def retrieve(
        self,
        query: str,
        query_vector: Sequence[float],
        scope: RetrievalScope,
        limit: int,
        candidates_per_arm: int = DEFAULT_CANDIDATES_PER_ARM,
    ) -> RetrievalResult:
        """Run both arms, tolerating a lexical-arm failure."""
        if not query_vector:
            raise BadRequestError("retrieve() requires a non-empty query vector")
        if not has_searchable_tokens(query):
            raise BadRequestError("retrieve() requires a query with an alphanumeric token")
        top_k = clamp_top_k(limit)
        per_arm = max(1, min(MAX_TOP_K * 2, int(candidates_per_arm)))
        params = self._params(query, query_vector, scope, top_k, per_arm)
        connection = await self._connect()
        try:
            try:
                async with connection.cursor() as cursor:
                    await cursor.execute(RRF_SQL, params)
                    rows = await cursor.fetchall()
                return RetrievalResult(
                    chunks=self._rows_to_chunks(rows),
                    lexical_degraded=False,
                    candidates_per_arm=per_arm,
                )
            except Exception:
                await connection.rollback()
            try:
                async with connection.cursor() as cursor:
                    await cursor.execute(VECTOR_ONLY_SQL, params)
                    rows = await cursor.fetchall()
                return RetrievalResult(
                    chunks=self._rows_to_chunks(rows),
                    lexical_degraded=True,
                    candidates_per_arm=per_arm,
                )
            except Exception as exc:
                raise RetrievalError(f"Vector retrieval failed: {exc}") from exc
        finally:
            await connection.close()


__all__ = [
    "Retriever",
    "InMemoryRetriever",
    "PostgresRetriever",
    "RetrievalResult",
    "rrf_score",
    "sort_chunks",
    "clamp_top_k",
    "build_or_tsquery",
    "RRF_K",
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
]
