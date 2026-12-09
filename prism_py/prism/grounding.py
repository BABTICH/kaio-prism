"""Grounding: generate, verify, repair once, or abstain.

The invariant is simple: an answer is returned only when every factual sentence
coincidentally carries a valid citation and an independent verifier confirms
the cited passage supports it. A single repair pass may remove unsupported
claims. If anything still fails, the pipeline refuses.
"""

from __future__ import annotations

import re
import time
from typing import Awaitable, Callable, Sequence

from . import prompts
from .models import (
    AbstainReason,
    CitationContext,
    CitationId,
    ClaimVerdict,
    ClaimVerdictKind,
    GroundingOutcome,
    GroundingRun,
    HydratedPassage,
    SourceRef,
    VerificationReport,
)
from . import verify as verify_module

Generator = Callable[[str, str], Awaitable[str]]
Verifier = Callable[[str], Awaitable[VerificationReport]]

ABSTAIN_MESSAGE_FR = (
    "Ce point n'est pas couvert par les supports de cours disponibles. Je peux t'expliquer "
    "a partir de mes connaissances generales, mais ce ne sera pas source de ton cours."
)
ABSTAIN_MESSAGE_EN = (
    "This point is not covered by the available course materials. I can explain it from my "
    "general knowledge, but it will not be sourced from your course."
)
ABSTAIN_MESSAGE_AR = (
    "هذه النقطة غير مغطاة بمواد المراجعة المتاحة. يمكنني شرحها من معرفتي العامة، ولكن ذلك "
    "لن يكون موثقا من مقررك."
)

_CITATION_MARKER_RE = re.compile(r"\[[cC]\d{1,6}\]")


def abstain_message(language: str) -> str:
    """Localised abstain text; unknown languages fall back to French."""
    cleaned = language.strip().lower()
    if cleaned in {"en", "en-us", "en-gb", "english"}:
        return ABSTAIN_MESSAGE_EN
    if cleaned in {"ar", "ar-ma", "arabe", "arabic"}:
        return ABSTAIN_MESSAGE_AR
    return ABSTAIN_MESSAGE_FR


def final_text(run: GroundingRun, language: str = "fr") -> str:
    """The user-visible text, falling back to the abstain message."""
    if run.outcome.answer:
        return run.outcome.answer
    return abstain_message(language)


def _strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER_RE.sub("", text)


def _collapse_space_before_punctuation(text: str) -> str:
    out: list[str] = []
    pending_space = False
    for character in text:
        if character.isspace():
            pending_space = True
            continue
        if pending_space and character not in ".,;:!?)]":
            out.append(" ")
        pending_space = False
        out.append(character)
    return "".join(out)


def normalize_claim_text(text: str) -> str:
    """Normalise a claim for line matching, keeping words and digits."""
    without_citations = _strip_citation_markers(text)
    collapsed = _collapse_space_before_punctuation(" ".join(without_citations.split()))
    current = collapsed
    while True:
        next_text = current.lstrip("#>|-*+ ")
        numbered = next_text.lstrip("0123456789")
        after_number = numbered.lstrip(".):")
        trimmed = after_number.lstrip()
        if len(trimmed) == len(current):
            break
        current = trimmed
    return current.rstrip(".,;:!?*_`\")]").rstrip()


def strip_unsupported_lines(answer: str, flagged: Sequence[ClaimVerdict]) -> tuple[str, int]:
    """Remove answer lines the verifier flagged, measured against the answer."""
    if not flagged:
        return answer, 0
    flagged_keys = [normalize_claim_text(claim.text) for claim in flagged]
    flagged_keys = [key for key in flagged_keys if key]
    if not flagged_keys:
        return answer, 0
    removed = 0
    kept: list[str] = []
    for line in answer.splitlines(keepends=True):
        if not line.strip():
            kept.append(line)
            continue
        line_key = normalize_claim_text(line)
        hit = bool(line_key) and any(
            flagged_key in line_key or line_key in flagged_key for flagged_key in flagged_keys
        )
        if hit:
            removed += 1
        else:
            kept.append(line)
    return "".join(kept), removed


def collect_sources(context: CitationContext, answer: str) -> list[SourceRef]:
    """Only the citations the verified answer really uses, in first-use order."""
    seen: set[str] = set()
    sources: list[SourceRef] = []
    for marker in verify_module.extract_citation_markers(answer):
        if marker in seen:
            continue
        seen.add(marker)
        passage = context.passage_for(CitationId(marker))
        if passage is not None:
            sources.append(SourceRef.from_passage(CitationId(marker), passage))
    return sources


def citations_are_valid(context: CitationContext, answer: str) -> bool:
    """True when the answer cites at least one real passage and no unknown id."""
    markers = verify_module.extract_citation_markers(answer)
    if not markers:
        return False
    return all(context.contains(CitationId(marker)) for marker in markers)


def _uncited_report(answer: str) -> VerificationReport:
    text = answer.strip() or "empty answer"
    return VerificationReport.from_claims(
        [
            ClaimVerdict(
                text=text[:400],
                citation=None,
                verdict=ClaimVerdictKind.UNCITED,
            )
        ]
    )


def _normalize_answer(answer: str) -> str | None:
    trimmed = answer.strip()
    return trimmed or None


async def ground_answer(
    context: CitationContext,
    query: str,
    generator: Generator,
    verifier: Verifier,
) -> GroundingRun:
    """Run the full grounding state machine exactly once."""
    started = time.perf_counter()
    generated_chars = 0

    def finish(
        outcome: GroundingOutcome,
        report: VerificationReport | None = None,
        first_report: VerificationReport | None = None,
    ) -> GroundingRun:
        return GroundingRun(
            outcome=outcome,
            report=report,
            first_report=first_report,
            generated_chars=generated_chars,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    if context.is_empty():
        return finish(GroundingOutcome.abstained(AbstainReason.NO_PASSAGES))

    generation = prompts.build_generation_prompt(query, context)
    try:
        raw_answer = await generator(generation.system_prompt, generation.user_message)
    except Exception:
        return finish(GroundingOutcome.abstained(AbstainReason.GENERATOR_FAILED))

    first_answer = _normalize_answer(raw_answer)
    if first_answer is None:
        return finish(GroundingOutcome.abstained(AbstainReason.EMPTY_ANSWER))
    generated_chars += len(first_answer)

    if not citations_are_valid(context, first_answer):
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFICATION_FAILED),
            report=_uncited_report(first_answer),
        )

    first_report = await verifier(first_answer)
    if first_report.inconclusive:
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFIER_UNAVAILABLE),
            report=first_report,
        )
    if first_report.passed:
        return finish(
            GroundingOutcome.grounded(first_answer, collect_sources(context, first_answer)),
            report=first_report,
        )

    flagged = first_report.flagged()
    repair_message = prompts.build_repair_prompt(first_answer, flagged, context)
    try:
        raw_repair = await generator(generation.system_prompt, repair_message)
    except Exception:
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFICATION_FAILED),
            report=None,
            first_report=first_report,
        )

    repair_answer = _normalize_answer(raw_repair)
    if repair_answer is None:
        return finish(
            GroundingOutcome.abstained(AbstainReason.EMPTY_ANSWER),
            report=None,
            first_report=first_report,
        )
    generated_chars += len(repair_answer)

    _, removed = strip_unsupported_lines(first_answer, flagged)
    stripped, _ = strip_unsupported_lines(repair_answer, flagged)
    stripped = stripped.strip()
    if not stripped:
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFICATION_FAILED),
            report=first_report,
            first_report=first_report,
        )
    if not citations_are_valid(context, stripped):
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFICATION_FAILED),
            report=_uncited_report(stripped),
            first_report=first_report,
        )

    second_report = await verifier(stripped)
    if second_report.inconclusive:
        return finish(
            GroundingOutcome.abstained(AbstainReason.VERIFIER_UNAVAILABLE),
            report=second_report,
            first_report=first_report,
        )
    if second_report.passed:
        return finish(
            GroundingOutcome.repaired(stripped, collect_sources(context, stripped), removed),
            report=second_report,
            first_report=first_report,
        )
    return finish(
        GroundingOutcome.abstained(AbstainReason.VERIFICATION_FAILED),
        report=second_report,
        first_report=first_report,
    )


__all__ = [
    "Generator",
    "Verifier",
    "ABSTAIN_MESSAGE_FR",
    "ABSTAIN_MESSAGE_EN",
    "ABSTAIN_MESSAGE_AR",
    "abstain_message",
    "final_text",
    "normalize_claim_text",
    "strip_unsupported_lines",
    "collect_sources",
    "citations_are_valid",
    "ground_answer",
    "HydratedPassage",
    "CitationContext",
    "SourceRef",
    "ClaimVerdict",
    "VerificationReport",
]
