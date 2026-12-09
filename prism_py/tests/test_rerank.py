from __future__ import annotations

import asyncio

from prism.config import Config
from prism.models import RelevanceScale, RetrievedChunk
from prism.rerank import (
    LlmReranker,
    apply_scores,
    clamp_relevance,
    extract_scores,
    fallback_outcome,
    parse_candidate_number,
    tolerate_trailing_commas,
)


def _chunk(identifier: str, text: str = "passage", fusion: float = 0.03) -> RetrievedChunk:
    return RetrievedChunk(
        child_id=f"c-{identifier}",
        parent_chunk_id=f"p-{identifier}",
        document_id="d",
        document_title="Cours",
        section_path="Cardiologie",
        parent_text=text,
        child_text=text,
        fusion_score=fusion,
    )


def test_rerank_json_extraction_tolerates_real_model_shapes() -> None:
    fenced = 'Here you go:\n```json\n{"scores":[{"id":"c3","relevance":9}]}\n```\nDone.'
    parsed = extract_scores(fenced)
    assert parsed == [(3, 9.0, None)]

    prose = 'Sure. {"scores":[{"id":"c4","relevance":6,"why":"covers it"}]} Thanks.'
    assert extract_scores(prose)[0][:2] == (4, 6.0)

    trailing = '{"scores":[{"id":"c1","relevance":7,},],}'
    assert extract_scores(trailing)[0][:2] == (1, 7.0)
    assert tolerate_trailing_commas('{"why":"a, b","x":1,}') == '{"why":"a, b","x":1}'

    preamble = '{"note":"thinking"} then {"scores":[{"id":"c2","relevance":8}]}'
    assert extract_scores(preamble)[0][:2] == (2, 8.0)


def test_candidate_numbers_and_clamping() -> None:
    assert parse_candidate_number("c7") == 7
    assert parse_candidate_number("[c7]") == 7
    assert parse_candidate_number(" #12 ") == 12
    assert parse_candidate_number("5") == 5
    assert parse_candidate_number("c0") is None
    assert parse_candidate_number("passage 3") is None

    assert clamp_relevance(-3) == 0.0
    assert clamp_relevance(4.4) == 4.0
    assert clamp_relevance(7.5) == 8.0
    assert clamp_relevance(42) == 10.0


def test_apply_scores_ignores_hallucinated_ids_and_keeps_supplied_passages() -> None:
    chunks = [_chunk("1", fusion=0.03), _chunk("2", fusion=0.02), _chunk("3", fusion=0.01)]
    ranked = apply_scores(
        chunks,
        [(3, 9.0, "direct"), (77, 10.0, None), (99, 10.0, None)],
    )
    assert {item.chunk.child_id for item in ranked} == {chunk.child_id for chunk in chunks}
    assert ranked[0].chunk.child_id == "c-3"
    assert ranked[0].relevance == 9.0
    assert ranked[1].relevance == 0.0
    assert [item.rerank_rank for item in ranked] == [1, 2, 3]


def test_fallback_preserves_fusion_order_and_carries_no_score() -> None:
    chunks = [_chunk("1", fusion=0.03), _chunk("2", fusion=0.02), _chunk("3", fusion=0.01)]
    outcome = fallback_outcome(chunks, "model", 2)
    assert outcome.used_fallback
    assert outcome.scale is RelevanceScale.ZERO_TO_TEN
    assert [item.chunk.child_id for item in outcome.ranked] == ["c-1", "c-2"]
    assert all(item.relevance == 0.0 for item in outcome.ranked)


class _FailingClient:
    async def post(self, *_args, **_kwargs):
        raise RuntimeError("provider down")


def test_dedicated_rerank_failure_falls_back_to_fusion_order() -> None:
    config = Config(rerank_model="cohere/rerank-5-fast", openrouter_api_key="test")
    reranker = LlmReranker(config, client=_FailingClient())
    chunks = [_chunk("1", fusion=0.03), _chunk("2", fusion=0.02)]
    outcome = asyncio.run(reranker.rerank("question", chunks, keep=2))
    assert outcome.used_fallback
    assert outcome.scale is RelevanceScale.ZERO_TO_ONE
    assert [item.chunk.child_id for item in outcome.ranked] == ["c-1", "c-2"]
