"""Independent claim verification.

The verifier is a separate model call. Every failure that does not produce a
clean, conclusive verdict (timeout, HTTP error, empty output, malformed JSON,
unknown verdict) becomes an inconclusive report and the grounding layer
abstains. Nothing here may make a broken verification look like a pass.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from .config import Config
from .models import (
    CitationContext,
    CitationId,
    ClaimVerdict,
    ClaimVerdictKind,
    HydratedPassage,
    VerificationReport,
)
from . import prompts

VERIFICATION_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
VERIFY_TIMEOUT_SECONDS = 30.0
VERIFY_MAX_TOKENS = 8000
VERIFY_TEMPERATURE = 0.0


@dataclass(frozen=True, slots=True)
class VerifierConfig:
    """The minimum configuration needed for one verification call."""

    endpoint: str | None
    openrouter_api_key: str
    frontend_url: str = ""

    def effective_endpoint(self) -> str:
        """The endpoint actually used."""
        return self.endpoint or VERIFICATION_ENDPOINT

    @classmethod
    def from_config(cls, config: Config) -> "VerifierConfig":
        """Build from the application configuration."""
        return cls(
            endpoint=config.chat_url,
            openrouter_api_key=config.openrouter_api_key,
            frontend_url=config.provider_http_referer,
        )


def extract_citation_markers(answer: str) -> list[str]:
    """Every citation marker, in appearance order, deduplicated."""
    return prompts.extract_citation_markers(answer)


def _strip_markdown_fences(raw: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            out.append(line)
    joined = "\n".join(out)
    return joined if joined.strip() else raw


def _json_candidates(raw: str) -> list[str]:
    unfenced = _strip_markdown_fences(raw)
    candidates: list[str] = []
    start = unfenced.find("{")
    end = unfenced.rfind("}")
    if 0 <= start < end:
        candidates.append(unfenced[start : end + 1])
    trimmed = unfenced.strip()
    if trimmed and trimmed not in candidates:
        candidates.append(trimmed)
    return candidates


def _strip_brackets(value: str) -> str:
    trimmed = value.strip()
    if trimmed.startswith("[") and trimmed.endswith("]"):
        trimmed = trimmed[1:-1]
    return trimmed.strip().lower()


def _to_verdict(raw: dict[str, Any]) -> ClaimVerdict | None:
    verdict = ClaimVerdictKind.parse(str(raw.get("verdict", "")))
    if verdict is None:
        return None
    text = str(raw.get("text", "")).strip()
    if not text:
        return None
    citation_value = raw.get("citation")
    citation: CitationId | None = None
    if isinstance(citation_value, str):
        cleaned = _strip_brackets(citation_value)
        if cleaned:
            citation = CitationId(cleaned)
    if verdict.is_supported() and citation is None:
        # A supported verdict with no citation is malformed and fails closed.
        return None
    return ClaimVerdict(text=text, citation=citation, verdict=verdict)


def parse_verification_json(raw: str) -> list[ClaimVerdict] | None:
    """Parse the verifier payload; None means no usable claims were found.

    A single unknown verdict fails the whole payload closed. Dropping that
    entry and approving the rest would turn a broken verifier into a pass.
    """
    if not raw or not raw.strip():
        return None
    for candidate in _json_candidates(raw):
        payload: Any
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            items = payload.get("claims")
        elif isinstance(payload, list):
            items = payload
        else:
            continue
        if not isinstance(items, list):
            continue
        claims: list[ClaimVerdict] = []
        for item in items:
            if not isinstance(item, dict):
                return None
            verdict = _to_verdict(item)
            if verdict is None:
                return None
            claims.append(verdict)
        if claims:
            return claims
    return None


def extract_message_content(raw: str) -> str | None:
    """Read choices[0].message.content from a chat-completions response."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        joined = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
        return joined or None
    return None


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(answer: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    for character in answer:
        current.append(character)
        if character in ".!?\n":
            sentences.append("".join(current))
            current = []
    if "".join(current).strip():
        sentences.append("".join(current))
    return sentences


def strip_unsupported_sentences(answer: str, report: VerificationReport) -> tuple[str, int]:
    """Remove sentences the report judged unsupported or uncited."""
    flagged = [
        _normalize_sentence(claim.text)
        for claim in report.claims
        if not claim.verdict.is_supported()
    ]
    flagged = [key for key in flagged if key]
    if not flagged:
        return answer, 0
    kept: list[str] = []
    removed = 0
    for sentence in _split_sentences(answer):
        key = _normalize_sentence(sentence)
        if key and any(flagged_key in key for flagged_key in flagged):
            removed += 1
            continue
        kept.append(sentence)
    return "".join(kept).strip(), removed


def _body(
    config: VerifierConfig,
    model: str,
    request: prompts.VerifierPrompt,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_message},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


async def request_verdicts(
    client: Any,
    config: VerifierConfig,
    model: str,
    request: prompts.VerifierPrompt,
    timeout: float = VERIFY_TIMEOUT_SECONDS,
    max_tokens: int = VERIFY_MAX_TOKENS,
    temperature: float = VERIFY_TEMPERATURE,
) -> VerificationReport:
    """One verification round-trip. Raises only for transport or shape errors."""
    headers = {
        "Authorization": f"Bearer {config.openrouter_api_key}",
        "X-Title": "Medosa RAG v2 Verifier",
    }
    if config.frontend_url.strip():
        headers["HTTP-Referer"] = config.frontend_url
    response = await client.post(
        config.effective_endpoint(),
        json=_body(config, model, request, max_tokens, temperature),
        headers=headers,
        timeout=timeout,
    )
    if int(response.status_code) < 200 or int(response.status_code) >= 300:
        raise RuntimeError(f"verifier HTTP {response.status_code}: {response.text[:300]}")
    content = extract_message_content(response.text)
    if content is None:
        raise RuntimeError(f"no assistant content: {response.text[:300]}")
    claims = parse_verification_json(content)
    if claims is None:
        raise RuntimeError(f"unparsable claims: {content[:300]}")
    return VerificationReport.from_claims(claims)


async def verify_answer(
    client: Any,
    config: VerifierConfig,
    model: str,
    answer: str,
    passages: Sequence[HydratedPassage],
    timeout: float = VERIFY_TIMEOUT_SECONDS,
    max_tokens: int = VERIFY_MAX_TOKENS,
) -> VerificationReport:
    """Ask the verifier whether every claim is supported.

    Never raises for a verifier-side problem: timeout, HTTP failure, or bad
    JSON after one retry yields an inconclusive report.
    """
    if not passages:
        return VerificationReport.inconclusive_report("no passages to verify against")
    context = CitationContext.new(passages)
    request = prompts.build_verifier_prompt(answer, context)

    try:
        return await request_verdicts(client, config, model, request, timeout, max_tokens)
    except Exception as first_error:
        if _is_timeout(first_error):
            return VerificationReport.inconclusive_report(
                f"verifier timed out after {timeout:g}s"
            )
        try:
            return await request_verdicts(client, config, model, request, timeout, max_tokens)
        except Exception as second_error:
            return VerificationReport.inconclusive_report(
                f"verifier unavailable: {first_error}; retry: {second_error}"
            )


def _is_timeout(error: Exception) -> bool:
    name = type(error).__name__.lower()
    return "timeout" in name or "timeout" in str(error).lower()


class HttpVerifier:
    """Callable verifier backed by the configured provider."""

    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self.verifier_config = VerifierConfig.from_config(config)
        self._client = client

    def _client_or_create(self) -> Any:
        if self._client is not None:
            return self._client
        import httpx

        self._client = httpx.AsyncClient(timeout=self.config.verify_timeout_seconds)
        return self._client

    async def verify(
        self, answer: str, passages: Sequence[HydratedPassage]
    ) -> VerificationReport:
        """Verify an answer against the supplied passages."""
        return await verify_answer(
            self._client_or_create(),
            self.verifier_config,
            self.config.llm_verifier_model,
            answer,
            passages,
            timeout=self.config.verify_timeout_seconds,
            max_tokens=self.config.verify_max_tokens,
        )

    __call__ = verify


__all__ = [
    "VerifierConfig",
    "Verifier",
    "HttpVerifier",
    "verify_answer",
    "request_verdicts",
    "parse_verification_json",
    "extract_message_content",
    "extract_citation_markers",
    "strip_unsupported_sentences",
    "VERIFICATION_ENDPOINT",
]
