"""Value types shared across the Kaio Prism v2 pipeline.

The pipeline keeps its types deliberately plain: dataclasses and small enums
that serialize to JSON without a framework. That makes traces, API payloads,
and tests use the same objects as the runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Documents and chunks
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Document:
    """A stored document and its ingestion state."""

    id: str
    title: str
    filename: str
    r2_key: str = ""
    module_id: str | None = None
    rag_module_id: str | None = None
    semester_id: str | None = None
    status: str = "processing"
    failure_reason: str | None = None
    page_count: int | None = None
    chunk_count: int | None = None
    content_hash: str | None = None
    language: str = "fr"
    doc_kind: str = "course"
    created_at: str = ""
    updated_at: str = ""
    # Extracted text is kept for offline stores so reindex is re-runnable.
    content: str | None = None

    def public_dict(self) -> dict[str, Any]:
        """API representation without raw extracted text."""
        return {
            "id": self.id,
            "title": self.title,
            "filename": self.filename,
            "r2_key": self.r2_key,
            "module_id": self.module_id,
            "rag_module_id": self.rag_module_id,
            "semester_id": self.semester_id,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class ChildChunk:
    """The small unit embedded and matched against a query."""

    id: str
    document_id: str
    parent_chunk_id: str
    chunk_index: int
    text_content: str
    section_path: str | None = None
    embedding: list[float] | None = None
    contextual_header: str | None = None

    def to_row(self) -> dict[str, Any]:
        """Database-friendly representation."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "parent_chunk_id": self.parent_chunk_id,
            "chunk_index": self.chunk_index,
            "text_content": self.text_content,
            "section_path": self.section_path,
            "embedding": self.embedding,
        }


@dataclass(slots=True)
class ParentChunk:
    """The coherent section the model reads and a citation points at."""

    id: str
    document_id: str
    chunk_index: int
    section_path: str | None
    text_content: str
    child_chunks: list[ChildChunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RetrievalScope:
    """Optional narrowing of the search space."""

    document_id: str | None = None
    module_id: str | None = None
    rag_module_id: str | None = None

    def is_scoped(self) -> bool:
        """True when the caller restricted the search in some way."""
        return bool(self.document_id or self.module_id or self.rag_module_id)

    @classmethod
    def for_document(cls, document_id: str) -> "RetrievalScope":
        """Scope to a single document."""
        return cls(document_id=document_id)


@dataclass(slots=True)
class RetrievedChunk:
    """One fused passage, ready for reranking and grounding."""

    child_id: str
    parent_chunk_id: str
    document_id: str
    document_title: str
    section_path: str | None
    parent_text: str
    child_text: str
    vector_rank: int | None = None
    fts_rank: int | None = None
    fusion_score: float = 0.0

    @property
    def rrf_score(self) -> float:
        """Alias kept for callers that use the Rust name."""
        return self.fusion_score

    def to_dict(self) -> dict[str, Any]:
        """Serializable retrieval row."""
        return {
            "child_id": self.child_id,
            "parent_chunk_id": self.parent_chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "section_path": self.section_path,
            "parent_text": self.parent_text,
            "child_text": self.child_text,
            "vector_rank": self.vector_rank,
            "fts_rank": self.fts_rank,
            "fusion_score": self.fusion_score,
        }


@dataclass(slots=True)
class RetrievalResult:
    """Outcome of one retrieval call."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    lexical_degraded: bool = False
    candidates_per_arm: int = 0


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------


class RelevanceScale(str, Enum):
    """The range reranker scores live on."""

    ZERO_TO_ONE = "0-1"
    ZERO_TO_TEN = "0-10"

    @property
    def label(self) -> str:
        """Human-readable scale."""
        return self.value


@dataclass(slots=True)
class RerankedCandidate:
    """A candidate with its calibrated relevance."""

    chunk: RetrievedChunk
    relevance: float
    why: str | None = None
    rerank_rank: int = 0


@dataclass(slots=True)
class RerankOutcome:
    """Result of one rerank attempt."""

    ranked: list[RerankedCandidate] = field(default_factory=list)
    used_fallback: bool = False
    model_used: str = ""
    scale: RelevanceScale = RelevanceScale.ZERO_TO_TEN


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GateDecision:
    """The gate's decision and everything needed to trace it."""

    passed: bool
    gate: str
    chunks: list[RerankedCandidate] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    top_score: float = 0.0
    message: str | None = None

    @property
    def abstained(self) -> bool:
        """True when the pipeline must refuse."""
        return not self.passed


# ---------------------------------------------------------------------------
# Grounding and citations
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class HydratedPassage:
    """A passage plus the metadata a citation needs."""

    document_id: str
    document_title: str
    section_path: str | None
    text: str
    relevance: int = 0
    parent_chunk_id: str | None = None

    def normalized(self) -> "HydratedPassage":
        """Trim free text and clamp relevance into 0..100."""
        title = self.document_title.strip()
        section = self.section_path.strip() if self.section_path else None
        if section == "":
            section = None
        return HydratedPassage(
            document_id=self.document_id,
            document_title=title,
            section_path=section,
            text=self.text.strip(),
            relevance=max(0, min(100, int(self.relevance))),
            parent_chunk_id=self.parent_chunk_id,
        )


@dataclass(frozen=True, slots=True)
class CitationId:
    """A citation label such as ``c1``."""

    value: str

    @classmethod
    def numbered(cls, number: int) -> "CitationId":
        """Build the label for the n-th passage (1-based)."""
        return cls(f"c{number}")

    def is_valid(self) -> bool:
        """True for ``c`` followed by a positive decimal integer."""
        digits = self.value[1:] if self.value.startswith("c") else ""
        return (
            len(digits) > 0
            and len(digits) <= 6
            and not digits.startswith("0")
            and digits.isascii()
            and digits.isdigit()
        )

    def __str__(self) -> str:
        return self.value


@dataclass(slots=True)
class PassageBlock:
    """A passage footprint inside a rendered citation context."""

    citation_id: CitationId
    passage_index: int


@dataclass(slots=True)
class SourceRef:
    """One item of the public sources payload."""

    citation_id: str
    document_id: str
    document_title: str
    section_path: str | None
    snippet: str
    parent_chunk_id: str | None = None

    @classmethod
    def from_passage(cls, citation_id: CitationId, passage: HydratedPassage) -> "SourceRef":
        """Build a source reference from a labelled passage."""
        return cls(
            citation_id=citation_id.value,
            document_id=passage.document_id,
            document_title=passage.document_title,
            section_path=passage.section_path,
            snippet=passage.text,
            parent_chunk_id=passage.parent_chunk_id,
        )


@dataclass(slots=True)
class CitationContext:
    """The passages the model may cite, with stable labels."""

    passages: list[HydratedPassage] = field(default_factory=list)
    blocks: list[PassageBlock] = field(default_factory=list)

    @classmethod
    def new(cls, passages: Iterable[HydratedPassage]) -> "CitationContext":
        """Build a context, dropping blank passages before numbering."""
        kept: list[HydratedPassage] = []
        for passage in passages:
            normalized = passage.normalized()
            if normalized.text:
                kept.append(normalized)
        blocks = [
            PassageBlock(citation_id=CitationId.numbered(index + 1), passage_index=index)
            for index in range(len(kept))
        ]
        return cls(passages=kept, blocks=blocks)

    def __len__(self) -> int:
        return len(self.passages)

    def is_empty(self) -> bool:
        """True when there is nothing to cite."""
        return not self.passages

    def passage_for(self, citation_id: CitationId) -> HydratedPassage | None:
        """Resolve a marker to its passage."""
        for block in self.blocks:
            if block.citation_id == citation_id:
                return self.passages[block.passage_index]
        return None

    def contains(self, citation_id: CitationId) -> bool:
        """True when the label exists in this context."""
        return any(block.citation_id == citation_id for block in self.blocks)

    def available_ids(self) -> list[str]:
        """Every citation label, in order."""
        return [block.citation_id.value for block in self.blocks]


class ClaimVerdictKind(str, Enum):
    """What the verifier decided about one claim."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNCITED = "uncited"

    @classmethod
    def parse(cls, raw: str) -> "ClaimVerdictKind | None":
        """Parse a wire value, returning None for unknown verdicts."""
        try:
            return cls(raw.strip().lower())
        except ValueError:
            return None

    def is_supported(self) -> bool:
        """True when the claim passed."""
        return self is ClaimVerdictKind.SUPPORTED


@dataclass(slots=True)
class ClaimVerdict:
    """One checkable claim produced by the verifier."""

    text: str
    citation: CitationId | None
    verdict: ClaimVerdictKind

    def to_dict(self) -> dict[str, Any]:
        """Wire representation."""
        return {
            "text": self.text,
            "citation": self.citation.value if self.citation else None,
            "verdict": self.verdict.value,
        }


@dataclass(slots=True)
class VerificationReport:
    """Outcome of the independent verification pass."""

    claims: list[ClaimVerdict] = field(default_factory=list)
    supported: int = 0
    unsupported: int = 0
    uncited: int = 0
    passed: bool = False
    inconclusive: bool = False
    reason: str | None = None

    @classmethod
    def from_claims(cls, claims: list[ClaimVerdict]) -> "VerificationReport":
        """Derive counts and the pass flag from claims."""
        supported = sum(1 for claim in claims if claim.verdict.is_supported())
        unsupported = sum(1 for claim in claims if claim.verdict is ClaimVerdictKind.UNSUPPORTED)
        uncited = sum(1 for claim in claims if claim.verdict is ClaimVerdictKind.UNCITED)
        inconclusive = not claims
        return cls(
            claims=claims,
            supported=supported,
            unsupported=unsupported,
            uncited=uncited,
            passed=(not inconclusive and unsupported == 0 and uncited == 0),
            inconclusive=inconclusive,
            reason=None,
        )

    @classmethod
    def inconclusive_report(cls, reason: str) -> "VerificationReport":
        """Fail-closed report for timeout, HTTP error, or malformed JSON."""
        claim = ClaimVerdict(
            text=reason,
            citation=None,
            verdict=ClaimVerdictKind.UNCITED,
        )
        return cls(
            claims=[claim],
            supported=0,
            unsupported=0,
            uncited=1,
            passed=False,
            inconclusive=True,
            reason=reason,
        )

    def flagged(self) -> list[ClaimVerdict]:
        """Claims the repair pass must drop or ground."""
        return [claim for claim in self.claims if not claim.verdict.is_supported()]

    def flagged_count(self) -> int:
        """Number of failing claims."""
        return self.unsupported + self.uncited

    def to_summary(self) -> dict[str, Any]:
        """SSE-friendly summary."""
        return {
            "supported": self.supported,
            "unsupported": self.unsupported,
            "uncited": self.uncited,
            "passed": self.passed,
            "inconclusive": self.inconclusive,
        }


class AbstainReason(str, Enum):
    """Why grounding refused to answer."""

    NO_PASSAGES = "no_passages"
    GENERATOR_FAILED = "generator_failed"
    EMPTY_ANSWER = "empty_answer"
    VERIFICATION_FAILED = "verification_failed"
    VERIFIER_UNAVAILABLE = "verifier_unavailable"


@dataclass(slots=True)
class GroundingOutcome:
    """The final grounding decision."""

    kind: str
    answer: str | None = None
    sources: list[SourceRef] = field(default_factory=list)
    removed: int = 0
    reason: AbstainReason | None = None

    @classmethod
    def grounded(cls, answer: str, sources: list[SourceRef]) -> "GroundingOutcome":
        """An answer verified on the first pass."""
        return cls(kind="grounded", answer=answer, sources=sources)

    @classmethod
    def repaired(
        cls, answer: str, sources: list[SourceRef], removed: int
    ) -> "GroundingOutcome":
        """An answer that passed verification after one repair pass."""
        return cls(kind="repaired", answer=answer, sources=sources, removed=removed)

    @classmethod
    def abstained(cls, reason: AbstainReason) -> "GroundingOutcome":
        """A refusal."""
        return cls(kind="abstained", reason=reason)

    @property
    def abstained_now(self) -> bool:
        """True when no answer may be returned."""
        return self.kind == "abstained"

    @property
    def gate_slug(self) -> str:
        """Stable trace slug."""
        if self.reason is not None:
            return self.reason.value
        return self.kind

    def cited_chunk_ids(self) -> list[str]:
        """Parent chunk ids the answer relies on, in order."""
        seen: list[str] = []
        for source in self.sources:
            chunk_id = source.parent_chunk_id
            if chunk_id and chunk_id not in seen:
                seen.append(chunk_id)
        return seen

    def to_dict(self) -> dict[str, Any]:
        """Serializable outcome."""
        payload: dict[str, Any] = {
            "kind": self.kind,
            "answer": self.answer,
            "sources": [
                {
                    "citation_id": source.citation_id,
                    "document_id": source.document_id,
                    "document_title": source.document_title,
                    "section_path": source.section_path,
                    "snippet": source.snippet,
                    "parent_chunk_id": source.parent_chunk_id,
                }
                for source in self.sources
            ],
            "cited_chunk_ids": self.cited_chunk_ids(),
        }
        if self.reason is not None:
            payload["reason"] = self.reason.value
        if self.kind == "repaired":
            payload["removed"] = self.removed
        return payload


@dataclass(slots=True)
class GroundingRun:
    """Everything one grounding run produced, including diagnostics."""

    outcome: GroundingOutcome
    report: VerificationReport | None = None
    first_report: VerificationReport | None = None
    generated_chars: int = 0
    elapsed_ms: int = 0


# ---------------------------------------------------------------------------
# Public API and traces
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SearchSource:
    """A citation target returned by the search endpoint."""

    citation_id: str
    document_id: str
    document_title: str
    section_path: str | None
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        """Exactly the public field set."""
        return {
            "citation_id": self.citation_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "section_path": self.section_path,
            "snippet": self.snippet,
        }


@dataclass(slots=True)
class SearchResponse:
    """The public search response."""

    answer: str | None
    sources: list[SearchSource]
    abstained: bool
    gate: str | None
    latency_ms: int

    def to_dict(self) -> dict[str, Any]:
        """Exactly the public wire shape."""
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "abstained": self.abstained,
            "gate": self.gate,
            "latency_ms": self.latency_ms,
        }


@dataclass(slots=True)
class AnswerTrace:
    """One answer trace row."""

    query: str
    outcome: str
    gate: str | None = None
    cited_chunk_ids: list[str] = field(default_factory=list)
    top_score: float | None = None
    latency_ms: int = 0
    created_at: str = ""
    user_id: str = "00000000-0000-0000-0000-000000000000"

    def to_dict(self) -> dict[str, Any]:
        """Serializable trace."""
        return {
            "query": self.query,
            "outcome": self.outcome,
            "gate": self.gate,
            "cited_chunk_ids": list(self.cited_chunk_ids),
            "top_score": self.top_score,
            "latency_ms": self.latency_ms,
            "created_at": self.created_at,
        }


def finite(value: float) -> bool:
    """True for a finite float."""
    return not (math.isnan(value) or math.isinf(value))


__all__ = [
    "Document",
    "ChildChunk",
    "ParentChunk",
    "RetrievalScope",
    "RetrievedChunk",
    "RetrievalResult",
    "RelevanceScale",
    "RerankedCandidate",
    "RerankOutcome",
    "GateDecision",
    "HydratedPassage",
    "CitationId",
    "PassageBlock",
    "SourceRef",
    "CitationContext",
    "ClaimVerdictKind",
    "ClaimVerdict",
    "VerificationReport",
    "AbstainReason",
    "GroundingOutcome",
    "GroundingRun",
    "SearchSource",
    "SearchResponse",
    "AnswerTrace",
]
