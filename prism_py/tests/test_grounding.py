from __future__ import annotations

import asyncio

from prism.grounding import (
    CitationContext,
    ClaimVerdict,
    ClaimVerdictKind,
    HydratedPassage,
    VerificationReport,
    ground_answer,
)


def _context() -> CitationContext:
    return CitationContext.new(
        [
            HydratedPassage(
                document_id="d1",
                document_title="Cours de cardiologie",
                section_path="Insuffisance cardiaque",
                text="L'HTA se traite par IEC. Le ventricule gauche a une paroi epaisse.",
                relevance=90,
                parent_chunk_id="p1",
            )
        ]
    )


def _supported(text: str) -> ClaimVerdict:
    return ClaimVerdict(text=text, citation=None, verdict=ClaimVerdictKind.SUPPORTED)


def _unsupported(text: str) -> ClaimVerdict:
    return ClaimVerdict(text=text, citation=None, verdict=ClaimVerdictKind.UNSUPPORTED)


class Scripted:
    def __init__(self, answers: list[str], reports: list[VerificationReport]) -> None:
        self.answers = list(answers)
        self.reports = list(reports)
        self.prompts: list[str] = []

    async def generator(self, _system: str, user: str) -> str:
        self.prompts.append(user)
        return self.answers.pop(0)

    async def verifier(self, _answer: str) -> VerificationReport:
        return self.reports.pop(0)


def _run(script: Scripted, query: str = "traitement"):
    return asyncio.run(
        ground_answer(_context(), query, script.generator, script.verifier)
    )


def test_grounding_repairs_once_and_returns_verified_answer() -> None:
    script = Scripted(
        [
            "L'HTA se traite par IEC [c1].\nLe seuil est de 200 mmHg [c1].",
            "L'HTA se traite par IEC [c1].",
        ],
        [
            VerificationReport.from_claims(
                [_supported("L'HTA se traite par IEC."), _unsupported("Le seuil est de 200 mmHg.")]
            ),
            VerificationReport.from_claims([_supported("L'HTA se traite par IEC.")]),
        ],
    )
    run = _run(script)
    assert run.outcome.kind == "repaired"
    assert run.outcome.answer is not None
    assert "IEC [c1]" in run.outcome.answer
    assert "200 mmHg" not in run.outcome.answer
    assert run.outcome.removed == 1
    assert run.outcome.cited_chunk_ids() == ["p1"]
    assert len(script.prompts) == 2
    assert "Le seuil est de 200 mmHg." in script.prompts[1]


def test_grounding_abstains_when_repair_still_fails() -> None:
    script = Scripted(
        ["Phrase inventee un [c1].", "Phrase inventee deux [c1]."],
        [
            VerificationReport.from_claims([_unsupported("Phrase inventee un.")]),
            VerificationReport.from_claims([_unsupported("Phrase inventee deux.")]),
        ],
    )
    run = _run(script)
    assert run.outcome.abstained_now
    assert run.outcome.gate_slug == "verification_failed"
    assert run.outcome.answer is None
    assert run.report is not None and not run.report.passed


def test_grounding_abstains_on_missing_citations_before_verification() -> None:
    script = Scripted(["Une phrase sans aucun marqueur."], [])
    run = _run(script)
    assert run.outcome.abstained_now
    assert run.outcome.gate_slug == "verification_failed"
    assert run.report is not None
    assert run.report.uncited == 1


def test_grounding_abstains_on_unknown_citation_id() -> None:
    script = Scripted(["Une phrase avec un faux marqueur [c9]."], [])
    run = _run(script)
    assert run.outcome.abstained_now
    assert run.outcome.gate_slug == "verification_failed"


def test_grounding_abstains_when_generator_fails() -> None:
    async def bad_generator(_system: str, _user: str) -> str:
        raise RuntimeError("provider 500")

    async def never_verifier(_answer: str) -> VerificationReport:
        raise AssertionError("verifier must not run")

    run = asyncio.run(ground_answer(_context(), "q", bad_generator, never_verifier))
    assert run.outcome.abstained_now
    assert run.outcome.gate_slug == "generator_failed"


def test_grounding_abstains_when_verifier_is_inconclusive() -> None:
    script = Scripted(
        ["L'HTA se traite par IEC [c1]."],
        [VerificationReport.inconclusive_report("timeout")],
    )
    run = _run(script)
    assert run.outcome.abstained_now
    assert run.outcome.gate_slug == "verifier_unavailable"
    assert len(script.prompts) == 1
