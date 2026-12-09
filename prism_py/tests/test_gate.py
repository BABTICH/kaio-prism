from __future__ import annotations

from prism.gate import (
    AbstainGate,
    GATE_BELOW_THRESHOLD,
    GATE_NO_CANDIDATES,
    GATE_RERANK,
    GATE_RERANK_FALLBACK,
    decide,
    decide_abstain,
    decide_on_scale,
)
from prism.models import RelevanceScale, RerankedCandidate, RetrievedChunk, RetrievalScope


def _candidate(identifier: str, relevance: float, fusion: float = 1.0 / 61.0) -> RerankedCandidate:
    return RerankedCandidate(
        chunk=RetrievedChunk(
            child_id=f"c-{identifier}",
            parent_chunk_id=f"p-{identifier}",
            document_id="d",
            document_title="Cours",
            section_path=None,
            parent_text="parent",
            child_text="child",
            fusion_score=fusion,
        ),
        relevance=relevance,
        rerank_rank=1,
    )


def test_zero_to_ten_threshold_and_rescue() -> None:
    gate = AbstainGate()
    unscoped = RetrievalScope()

    passing = decide(gate, [_candidate("1", 3.0)], unscoped, False)
    assert passing.passed
    assert passing.gate == GATE_RERANK

    failing = decide(gate, [_candidate("1", 2.9)], unscoped, False)
    assert not failing.passed
    assert failing.gate == GATE_BELOW_THRESHOLD

    rescued = decide(gate, [_candidate("1", 2.0)], RetrievalScope.for_document("d"), False)
    assert rescued.passed
    assert len(rescued.chunks) == 1

    too_weak = decide(gate, [_candidate("1", 1.0)], RetrievalScope.for_document("d"), False)
    assert not too_weak.passed


def test_zero_to_one_floor_is_twenty_percent() -> None:
    gate = AbstainGate()
    strong = decide_on_scale(
        gate,
        [_candidate("1", 0.79), _candidate("2", 0.34), _candidate("3", 0.0019)],
        RetrievalScope(),
        False,
        RelevanceScale.ZERO_TO_ONE,
    )
    assert strong.passed
    assert len(strong.chunks) == 2

    noise = decide_on_scale(
        gate,
        [_candidate("1", 0.004), _candidate("2", 0.001)],
        RetrievalScope(),
        False,
        RelevanceScale.ZERO_TO_ONE,
    )
    assert not noise.passed
    assert noise.gate == GATE_BELOW_THRESHOLD

    scoped_rescue = decide_on_scale(
        gate,
        [_candidate("1", 0.15)],
        RetrievalScope.for_document("d"),
        False,
        RelevanceScale.ZERO_TO_ONE,
    )
    assert scoped_rescue.passed


def test_empty_and_fallback_paths_are_explicit() -> None:
    empty = decide(AbstainGate(), [], RetrievalScope(), False)
    assert not empty.passed
    assert empty.gate == GATE_NO_CANDIDATES
    assert empty.message

    scoped_fallback = decide(
        AbstainGate(),
        [_candidate("1", 0.0)],
        RetrievalScope.for_document("d"),
        True,
    )
    assert scoped_fallback.passed
    assert scoped_fallback.gate == GATE_RERANK_FALLBACK
    assert len(scoped_fallback.chunks) == 1

    unscoped_fallback = decide(AbstainGate(), [_candidate("1", 0.0)], RetrievalScope(), True)
    assert not unscoped_fallback.passed
    assert unscoped_fallback.gate == GATE_RERANK_FALLBACK

    embedding = decide_abstain("embedding_error", "provider down")
    assert embedding.gate == "embedding_error"
    assert embedding.message == "provider down"
