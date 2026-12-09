from __future__ import annotations

import asyncio

from prism.models import (
    ClaimVerdict,
    ClaimVerdictKind,
    HydratedPassage,
    VerificationReport,
)
from prism.verify import (
    VerifierConfig,
    extract_message_content,
    parse_verification_json,
    strip_unsupported_sentences,
    verify_answer,
)


def test_parse_verification_json_accepts_fences_and_bare_arrays() -> None:
    raw = '```json\n{"claims":[{"text":"A.","citation":"c1","verdict":"supported"}]}\n```'
    claims = parse_verification_json(raw)
    assert claims is not None
    assert claims[0].verdict is ClaimVerdictKind.SUPPORTED
    assert claims[0].citation is not None and claims[0].citation.value == "c1"

    bare = '[{"text":"B.","citation":"[c2]","verdict":"uncited"}]'
    claims = parse_verification_json(bare)
    assert claims is not None
    assert claims[0].citation is not None and claims[0].citation.value == "c2"


def test_verifier_fails_closed_on_bad_output() -> None:
    assert parse_verification_json("") is None
    assert parse_verification_json("   ") is None
    assert parse_verification_json("not json at all") is None
    assert parse_verification_json('{"claims": [ {') is None
    assert parse_verification_json('{"result":[]}') is None

    unknown = parse_verification_json('{"claims":[{"text":"E.","verdict":"maybe"}]}')
    assert unknown is None

    empty = VerificationReport.from_claims([])
    assert empty.inconclusive
    assert not empty.passed


def test_unknown_verdict_makes_the_whole_payload_fail_closed() -> None:
    claims = parse_verification_json(
        '{"claims":[{"text":"E.","verdict":"maybe"},{"text":"F.","verdict":"supported"}]}'
    )
    assert claims is None
    supported_without_citation = parse_verification_json(
        '{"claims":[{"text":"F.","verdict":"supported"}]}'
    )
    assert supported_without_citation is None


def test_strip_unsupported_sentences_is_conservative() -> None:
    report = VerificationReport.from_claims(
        [
            ClaimVerdict(
                text="Le seuil est de 200 mmHg.",
                citation=None,
                verdict=ClaimVerdictKind.UNSUPPORTED,
            ),
            ClaimVerdict(
                text="Le traitement repose sur les IEC.",
                citation=None,
                verdict=ClaimVerdictKind.SUPPORTED,
            ),
        ]
    )
    kept, removed = strip_unsupported_sentences(
        "Le seuil est de 200 mmHg. Le traitement repose sur les IEC.", report
    )
    assert removed == 1
    assert "200 mmHg" not in kept
    assert "IEC" in kept


def test_extract_message_content_handles_parts() -> None:
    raw = '{"choices":[{"message":{"content":"{\\"claims\\":[]}"}}]}'
    assert extract_message_content(raw) == '{"claims":[]}'
    parts = '{"choices":[{"message":{"content":[{"text":"a"},{"text":"b"}]}}]}'
    assert extract_message_content(parts) == "ab"
    assert extract_message_content('{"choices":[]}') is None


class _TimeoutClient:
    async def post(self, *_args, **_kwargs):
        raise TimeoutError("provider timeout")


def test_verify_answer_timeout_is_inconclusive_not_a_pass() -> None:
    passages = [
        HydratedPassage(
            document_id="d",
            document_title="Cours",
            section_path=None,
            text="Le ventricule gauche ejecte le sang dans l'aorte.",
            relevance=90,
        )
    ]
    config = VerifierConfig(
        endpoint="http://unused.invalid/chat/completions",
        openrouter_api_key="test",
    )
    report = asyncio.run(
        verify_answer(
            _TimeoutClient(),
            config,
            "verifier-model",
            "Le ventricule gauche ejecte le sang [c1].",
            passages,
        )
    )
    assert report.inconclusive
    assert not report.passed
    assert report.reason and "timed out" in report.reason


def test_verify_answer_without_passages_is_inconclusive() -> None:
    config = VerifierConfig(endpoint=None, openrouter_api_key="test")
    report = asyncio.run(verify_answer(_TimeoutClient(), config, "m", "answer", []))
    assert report.inconclusive
    assert not report.passed
