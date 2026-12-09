from __future__ import annotations

import asyncio

from prism.models import ChildChunk, Document, ParentChunk, RetrievalScope
from prism.retrieval import (
    InMemoryRetriever,
    RRF_K,
    RRF_SQL,
    rrf_score,
    sort_chunks,
)


def _corpus() -> tuple[list[Document], list[ParentChunk], list[ChildChunk]]:
    documents = [
        Document(id="d1", title="01-cardio.md", filename="01-cardio.md", status="ready", module_id="m1"),
        Document(id="d2", title="02-neuro.md", filename="02-neuro.md", status="ready", module_id="m2"),
    ]
    parents = [
        ParentChunk(id="p1", document_id="d1", chunk_index=0, section_path="Cardiologie", text_content="alpha beta"),
        ParentChunk(id="p2", document_id="d1", chunk_index=1, section_path="Cardiologie", text_content="beta gamma"),
        ParentChunk(id="p3", document_id="d2", chunk_index=0, section_path="Neurologie", text_content="delta epsilon"),
    ]
    children = [
        ChildChunk(
            id="c1",
            document_id="d1",
            parent_chunk_id="p1",
            chunk_index=0,
            text_content="alpha beta",
            section_path="Cardiologie",
            embedding=[1.0, 0.0],
        ),
        ChildChunk(
            id="c2",
            document_id="d1",
            parent_chunk_id="p2",
            chunk_index=1,
            text_content="beta gamma",
            section_path="Cardiologie",
            embedding=[0.8, 0.2],
        ),
        ChildChunk(
            id="c3",
            document_id="d2",
            parent_chunk_id="p3",
            chunk_index=2,
            text_content="delta epsilon",
            section_path="Neurologie",
            embedding=[0.0, 1.0],
        ),
    ]
    return documents, parents, children


def test_rrf_arithmetic_and_cross_arm_agreement() -> None:
    assert RRF_K == 60.0
    assert abs(rrf_score(1, 1) - (2.0 / 61.0)) < 1e-12
    assert abs(rrf_score(1, None) - (1.0 / 61.0)) < 1e-12
    assert abs(rrf_score(None, 3) - (1.0 / 63.0)) < 1e-12
    assert rrf_score(1, 1) > rrf_score(1, None)
    assert abs(rrf_score(None, 1) - rrf_score(1, None)) < 1e-12
    assert rrf_score(None, None) == 0.0
    assert rrf_score(0, None) == 0.0


def test_rrf_ordering_is_deterministic_on_ties() -> None:
    from prism.models import RetrievedChunk

    def chunk(child_id: str, vector: int | None, fts: int | None) -> RetrievedChunk:
        return RetrievedChunk(
            child_id=child_id,
            parent_chunk_id=f"p-{child_id}",
            document_id="d",
            document_title="d",
            section_path=None,
            parent_text="x",
            child_text="x",
            vector_rank=vector,
            fts_rank=fts,
            fusion_score=rrf_score(vector, fts),
        )

    chunks = [chunk("c3", 1, 1), chunk("c1", None, 1), chunk("c2", 1, None)]
    sort_chunks(chunks)
    assert [item.child_id for item in chunks] == ["c3", "c1", "c2"]


def test_inmemory_retrieval_fuses_and_deduplicates_by_parent() -> None:
    documents, parents, children = _corpus()
    # Duplicate the best child under the same parent: only the best parent hit survives.
    children.append(
        ChildChunk(
            id="c4",
            document_id="d1",
            parent_chunk_id="p1",
            chunk_index=3,
            text_content="alpha",
            section_path="Cardiologie",
            embedding=[1.0, 0.0],
        )
    )
    retriever = InMemoryRetriever(documents=documents, parents=parents, children=children)
    result = asyncio.run(
        retriever.retrieve("alpha beta", [1.0, 0.0], RetrievalScope(), limit=5)
    )
    assert result.chunks
    assert result.chunks[0].child_id in {"c1", "c4"}
    assert result.chunks[0].fusion_score > 0.03
    parent_ids = [chunk.parent_chunk_id for chunk in result.chunks]
    assert len(parent_ids) == len(set(parent_ids))
    assert "p1" in parent_ids


def test_inmemory_scope_filters_module_and_document() -> None:
    documents, parents, children = _corpus()
    retriever = InMemoryRetriever(documents=documents, parents=parents, children=children)

    by_module = asyncio.run(
        retriever.retrieve(
            "delta epsilon",
            [0.0, 1.0],
            RetrievalScope(module_id="m2"),
            limit=5,
        )
    )
    assert {chunk.document_id for chunk in by_module.chunks} == {"d2"}

    by_document = asyncio.run(
        retriever.retrieve(
            "alpha beta",
            [1.0, 0.0],
            RetrievalScope.for_document("d1"),
            limit=5,
        )
    )
    assert {chunk.document_id for chunk in by_document.chunks} == {"d1"}

    unknown = asyncio.run(
        retriever.retrieve(
            "alpha beta",
            [1.0, 0.0],
            RetrievalScope(document_id="missing"),
            limit=5,
        )
    )
    assert unknown.chunks == []


def test_postgres_sql_keeps_both_arms_and_true_rrf() -> None:
    assert "rag_v2_child_chunks" in RRF_SQL
    assert "rag_v2_parent_chunks" in RRF_SQL
    assert "FULL OUTER JOIN" in RRF_SQL
    assert "1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8)" in RRF_SQL
    assert "websearch_to_tsquery" in RRF_SQL
    assert "0.9 *" not in RRF_SQL
