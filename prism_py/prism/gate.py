"""The abstain gate.

The gate decides whether the corpus can answer the question. It reads the
calibrated reranker relevance rather than a raw cosine score and always returns
an explicit decision with a stable slug.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .models import GateDecision, RelevanceScale, RerankedCandidate, RetrievalScope

GATE_RERANK = "rerank"
GATE_RERANK_FALLBACK = "rerank_fallback"
GATE_VAULT_FILTERED = "vault_filtered"
GATE_EMBEDDING_ERROR = "embedding_error"
GATE_NO_CANDIDATES = "no_candidates"
GATE_BELOW_THRESHOLD = "below_threshold"

DEFAULT_MIN_RELEVANCE = 3.0
DEFAULT_RESCUE_RELEVANCE = 2.0
DEFAULT_MIN_SCORE_01 = 0.20
DEFAULT_RESCUE_SCORE_01 = 0.10


@dataclass(frozen=True, slots=True)
class AbstainGate:
    """Tunable relevance floors for the gate."""

    min_relevance: float = DEFAULT_MIN_RELEVANCE
    rescue_relevance: float = DEFAULT_RESCUE_RELEVANCE
    min_score_01: float = DEFAULT_MIN_SCORE_01
    rescue_score_01: float = DEFAULT_RESCUE_SCORE_01
    require_scoped_rescue: bool = True

    def allow_unscoped_rescue(self) -> "AbstainGate":
        """Allow the top-1 rescue even for an unscoped search."""
        return AbstainGate(
            min_relevance=self.min_relevance,
            rescue_relevance=self.rescue_relevance,
            min_score_01=self.min_score_01,
            rescue_score_01=self.rescue_score_01,
            require_scoped_rescue=False,
        )


def decide_abstain(gate_slug: str, message: str) -> GateDecision:
    """Build an abstain decision for a pre-retrieval failure."""
    return GateDecision(
        passed=False,
        gate=gate_slug,
        chunks=[],
        scores=[],
        top_score=0.0,
        message=message,
    )


def _grounded(gate: str, chunks: list[RerankedCandidate], top_score: float) -> GateDecision:
    return GateDecision(
        passed=True,
        gate=gate,
        chunks=chunks,
        scores=[candidate.relevance for candidate in chunks],
        top_score=top_score,
        message=None,
    )


def _abstained(gate: str, message: str, top_score: float) -> GateDecision:
    return GateDecision(
        passed=False,
        gate=gate,
        chunks=[],
        scores=[],
        top_score=top_score,
        message=message,
    )


def decide_on_scale(
    gate: AbstainGate,
    reranked: Sequence[RerankedCandidate],
    scope: RetrievalScope,
    used_fallback: bool,
    scale: RelevanceScale = RelevanceScale.ZERO_TO_TEN,
) -> GateDecision:
    """Decide whether the reranked candidates are good enough to answer from."""
    if not reranked:
        return _abstained(
            GATE_NO_CANDIDATES,
            "Aucun passage du corpus ne correspond a cette recherche.",
            0.0,
        )

    top_score = max(float(candidate.relevance) for candidate in reranked)

    if used_fallback:
        scoped = scope.is_scoped() or not gate.require_scoped_rescue
        if scoped and reranked[0].chunk.fusion_score > 0.0:
            return _grounded(GATE_RERANK_FALLBACK, [reranked[0]], top_score)
        return _abstained(
            GATE_RERANK_FALLBACK,
            "Le rerangement automatique a echoue et la recherche n'etait pas ciblee, "
            "donc je ne peux pas garantir la pertinence des passages.",
            top_score,
        )

    if scale is RelevanceScale.ZERO_TO_ONE:
        min_relevance = gate.min_score_01
        rescue_relevance = gate.rescue_score_01
        scale_label = "0-1"
    else:
        min_relevance = gate.min_relevance
        rescue_relevance = gate.rescue_relevance
        scale_label = "0-10"

    passing = [
        candidate for candidate in reranked if float(candidate.relevance) >= min_relevance
    ]
    if passing:
        return _grounded(GATE_RERANK, passing, top_score)

    scoped = scope.is_scoped() or not gate.require_scoped_rescue
    best = reranked[0]
    if scoped and float(best.relevance) >= rescue_relevance:
        return _grounded(GATE_RERANK, [best], top_score)

    return _abstained(
        GATE_BELOW_THRESHOLD,
        "Les passages trouves ne sont pas assez pertinents pour repondre "
        f"(meilleur score {top_score:.2f}, seuil {min_relevance:.2f} sur l'echelle {scale_label}).",
        top_score,
    )


def decide(
    gate: AbstainGate,
    reranked: Sequence[RerankedCandidate],
    scope: RetrievalScope,
    used_fallback: bool,
) -> GateDecision:
    """Decide on the default 0..10 chat scale."""
    return decide_on_scale(gate, reranked, scope, used_fallback, RelevanceScale.ZERO_TO_TEN)


def decide_with_limit(
    gate: AbstainGate,
    reranked: Sequence[RerankedCandidate],
    scope: RetrievalScope,
    used_fallback: bool,
    max_chunks: int,
) -> GateDecision:
    """Decide, then truncate a grounded outcome to ``max_chunks``."""
    decision = decide(gate, reranked, scope, used_fallback)
    if decision.passed and max_chunks > 0:
        decision.chunks = decision.chunks[:max_chunks]
        decision.scores = decision.scores[:max_chunks]
    return decision


__all__ = [
    "AbstainGate",
    "GateDecision",
    "decide",
    "decide_on_scale",
    "decide_with_limit",
    "decide_abstain",
    "GATE_RERANK",
    "GATE_RERANK_FALLBACK",
    "GATE_VAULT_FILTERED",
    "GATE_EMBEDDING_ERROR",
    "GATE_NO_CANDIDATES",
    "GATE_BELOW_THRESHOLD",
    "DEFAULT_MIN_RELEVANCE",
    "DEFAULT_RESCUE_RELEVANCE",
    "DEFAULT_MIN_SCORE_01",
    "DEFAULT_RESCUE_SCORE_01",
]
