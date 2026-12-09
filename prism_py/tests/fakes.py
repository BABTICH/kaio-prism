from __future__ import annotations

from pathlib import Path

from prism.config import Config
from prism.embedding import HashEmbedder
from prism.models import (
    CitationId,
    ClaimVerdict,
    ClaimVerdictKind,
    RelevanceScale,
    RerankOutcome,
    RerankedCandidate,
    RetrievedChunk,
    VerificationReport,
)
from prism.service import RagService
from prism.storage import InMemoryStore, LocalObjectStore


class FakeReranker:
    def __init__(self, relevance: float = 9.0) -> None:
        self.relevance = relevance
        self.calls = 0

    async def rerank(
        self,
        _query: str,
        candidates: list[RetrievedChunk],
        keep: int | None = None,
    ) -> RerankOutcome:
        self.calls += 1
        limited = candidates[:keep] if keep else candidates
        ranked = [
            RerankedCandidate(
                chunk=chunk,
                relevance=self.relevance,
                rerank_rank=index + 1,
            )
            for index, chunk in enumerate(limited)
        ]
        return RerankOutcome(
            ranked=ranked,
            used_fallback=False,
            model_used="fake/reranker",
            scale=RelevanceScale.ZERO_TO_TEN,
        )


class FakeGenerator:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    async def __call__(self, _system: str, _user: str) -> str:
        self.calls += 1
        return self.answer


class FakeVerifier:
    def __init__(self, citation: str = "c1") -> None:
        self.citation = citation
        self.calls = 0

    async def __call__(self, answer: str, _passages) -> VerificationReport:
        self.calls += 1
        claims = []
        if answer.strip():
            claims.append(
                ClaimVerdict(
                    text=answer.strip()[:120],
                    citation=CitationId(self.citation),
                    verdict=ClaimVerdictKind.SUPPORTED,
                )
            )
        return VerificationReport.from_claims(claims)


def make_config(root: Path) -> Config:
    return Config(
        store_backend="memory",
        embedding_mode="hash",
        embedding_dims=64,
        storage_root=str(root / "objects"),
        rerank_model="",
        default_search_limit=5,
        max_search_limit=20,
        snippet_chars=480,
    )


async def build_service(
    root: Path,
    relevance: float = 9.0,
    answer: str = "Le ventricule gauche a une paroi epaisse [c1].",
) -> tuple[RagService, InMemoryStore]:
    config = make_config(root)
    store = InMemoryStore()
    service = RagService(
        config=config,
        store=store,
        embedder=HashEmbedder(config.embedding_dims),
        reranker=FakeReranker(relevance),
        generator=FakeGenerator(answer),
        verifier=FakeVerifier(),
        object_store=LocalObjectStore(root / "objects"),
    )
    await service.ingest_text(
        "01-cardiologie.md",
        "# Cardiologie\n"
        "Le ventricule gauche a une paroi epaisse et ejecte le sang dans l'aorte.\n\n"
        "## Traitement\n"
        "L'HTA se traite par IEC et par regime pauvre en sel.\n",
        title="01-cardiologie.md",
    )
    return service, store
