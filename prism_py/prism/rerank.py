"""Reranking for Kaio Prism v2.

Two paths exist:

1. When ``RERANK_MODEL`` is set, a dedicated cross-encoder endpoint is called
   and its 0..1 relevance scores are used.
2. Otherwise a chat model judges each passage and returns strict JSON scores on
   0..10.

Both paths tolerate fences, prose, trailing commas, and duplicate or
hallucinated ids. When neither path produces usable scores the fusion order is
returned unchanged with ``used_fallback`` set. A reranker never invents a
passage that was not supplied.
"""

from __future__ import annotations

import json
import math
from typing import Any, Protocol, Sequence

from .config import Config
from .models import (
    RelevanceScale,
    RerankOutcome,
    RerankedCandidate,
    RetrievedChunk,
)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
RERANK_TIMEOUT_SECONDS = 8.0
DEDICATED_RERANK_TIMEOUT_SECONDS = 6.0
MAX_DEDICATED_CANDIDATES = 30
MAX_CANDIDATES = 40
MAX_PASSAGE_CHARS = 1200
MAX_RELEVANCE = 10.0
RERANK_MAX_TOKENS = 2048

RERANK_SYSTEM_PROMPT = (
    "You are a strict medical relevance judge for a study assistant. You will be given a "
    "student question and numbered candidate passages from course documents. For EACH "
    "candidate, rate how much the passage supports answering THAT question on an integer "
    "scale from 0 to 10: 0 = unrelated or a different topic entirely; 1-2 = shares "
    "vocabulary with the question but does not answer it; 3-4 = partially relevant "
    "background, or one detail of the answer; 5-6 = relevant, most of what is needed is "
    "present; 7-8 = directly answers the question; 9-10 = directly and completely answers "
    "it, quotable as the source. Judge semantics, not wording. Do not reward a passage for "
    "repeating the question words if it does not address the question. Be calibrated: most "
    "passages that merely mention the topic score 2 or 3, not 7. Reply with STRICT JSON "
    "ONLY, no prose and no markdown, in exactly this shape: "
    '{"scores":[{"id":"c1","relevance":7,"why":"short justification"}]}. Include every '
    'candidate id exactly once. "why" must be at most 15 words.'
)

STRICT_RETRY_REMINDER = (
    "Your previous reply was not valid JSON. Reply with ONLY the JSON object, no markdown "
    'fences and no commentary, exactly: {"scores":[{"id":"c1","relevance":0-10 integer,'
    '"why":"..."}, ...]}. Include every candidate id from the list exactly once.'
)


class Reranker(Protocol):
    """Scores candidate passages against the query."""

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        keep: int | None = None,
    ) -> RerankOutcome:
        """Return candidates re-scored, best first."""


def parse_candidate_number(raw: str) -> int | None:
    """Parse ``c7``, ``C7``, ``[c7]``, ``#7`` or ``7`` into 7."""
    trimmed = raw.strip().strip("[]")
    for prefix in ("c", "C", "#"):
        if trimmed.startswith(prefix):
            trimmed = trimmed[1:]
            break
    trimmed = trimmed.strip()
    if not trimmed.isdigit():
        return None
    number = int(trimmed)
    return number if number > 0 else None


def clamp_relevance(raw: float) -> float:
    """Round and clamp a 0..10 judgement."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    rounded = math.floor(value + 0.5)
    return float(max(0, min(int(MAX_RELEVANCE), rounded)))


def _strip_markdown_fences(raw: str) -> str:
    text = raw.replace("```json", "```").replace("```JSON", "```")
    if "```" not in text:
        return text
    first = text.find("```")
    after = text[first + 3 :]
    close = after.rfind("```")
    return after[:close] if close >= 0 else after


def json_objects(raw: str) -> list[str]:
    """Every brace-balanced object in model output, string-aware."""
    text = _strip_markdown_fences(raw)
    objects: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "{":
            index += 1
            continue
        start = index
        depth = 0
        in_string = False
        escaped = False
        end: int | None = None
        while index < len(text):
            character = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                index += 1
                continue
            if character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
            index += 1
        if end is None:
            break
        objects.append(text[start:end])
        index = end
    return objects


def extract_json_object(raw: str) -> str | None:
    """Return the first balanced JSON object."""
    objects = json_objects(raw)
    return objects[0] if objects else None


def tolerate_trailing_commas(text: str) -> str:
    """Drop commas that sit directly before a closing brace or bracket."""
    out: list[str] = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        character = text[index]
        if in_string:
            out.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            index += 1
            continue
        if character == '"':
            in_string = True
            out.append(character)
            index += 1
            continue
        if character == ",":
            next_index = index + 1
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
            if next_index < len(text) and text[next_index] in "}]":
                index += 1
                continue
        out.append(character)
        index += 1
    return "".join(out)


def _parse_scores_payload(json_text: str) -> list[tuple[int, float, str | None]]:
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        payload = json.loads(tolerate_trailing_commas(json_text))
    if isinstance(payload, dict):
        items = payload.get("scores")
    else:
        items = payload
    if not isinstance(items, list):
        raise ValueError("reply has no scores array")

    scored: list[tuple[int, float, str | None]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, str):
            identifier = raw_id
        elif isinstance(raw_id, (int, float)):
            identifier = str(raw_id)
        else:
            continue
        number = parse_candidate_number(identifier)
        if number is None:
            continue
        raw_relevance = item.get("relevance", item.get("score"))
        if not isinstance(raw_relevance, (int, float)):
            continue
        why = item.get("why", item.get("reason"))
        why_text = why.strip() if isinstance(why, str) and why.strip() else None
        scored.append((number, clamp_relevance(float(raw_relevance)), why_text))
    if not scored:
        raise ValueError("reply contained no usable score entries")
    return scored


def extract_scores(raw: str) -> list[tuple[int, float, str | None]]:
    """Parse scores from a model reply, trying every balanced object."""
    objects = json_objects(raw)
    if not objects:
        raise ValueError("no JSON object in reply")
    last_error: Exception | None = None
    for candidate in objects:
        try:
            return _parse_scores_payload(candidate)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
    raise ValueError(str(last_error) if last_error else "no usable scores")


def truncate_chars(text: str, max_chars: int) -> str:
    """Trim and truncate on a character boundary, marking the cut."""
    trimmed = text.strip()
    if len(trimmed) <= max_chars:
        return trimmed
    head = trimmed[:max_chars]
    cut = head.rfind(" ")
    if cut > max_chars // 2:
        head = head[:cut]
    return head.rstrip() + " [...]"


def format_passage(number: int, chunk: RetrievedChunk) -> str:
    """Render one candidate for the judging prompt."""
    section = chunk.section_path or "(sans section)"
    body = truncate_chars(chunk.child_text, MAX_PASSAGE_CHARS)
    return f"[c{number}] (document: {chunk.document_title} | section: {section}) {body}"


def build_user_message(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build the numbered candidate list for the chat judge."""
    parts = [f"QUESTION (french or english): {query.strip()}", "", f"CANDIDATE PASSAGES ({len(chunks)}):"]
    for index, chunk in enumerate(chunks):
        parts.append(format_passage(index + 1, chunk))
        parts.append("")
    parts.append("Return the JSON object now.")
    return "\n".join(parts)


def build_request_body(model: str, user_message: str) -> dict[str, Any]:
    """The non-streaming JSON-mode chat request body."""
    return {
        "model": model,
        "stream": False,
        "temperature": 0.0,
        "max_tokens": RERANK_MAX_TOKENS,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    }


def _clamp_for_scale(value: float, scale: RelevanceScale) -> float:
    if scale is RelevanceScale.ZERO_TO_ONE:
        return max(0.0, min(1.0, float(value)))
    return clamp_relevance(value)


def apply_scores(
    chunks: Sequence[RetrievedChunk],
    scores: Sequence[tuple[int, float, str | None]],
    scale: RelevanceScale = RelevanceScale.ZERO_TO_TEN,
) -> list[RerankedCandidate]:
    """Map score entries onto the supplied candidates and order them."""
    relevance = [0.0] * len(chunks)
    why: list[str | None] = [None] * len(chunks)
    seen = [False] * len(chunks)
    for number, value, reason in scores:
        index = number - 1
        if index < 0 or index >= len(chunks) or seen[index]:
            continue
        seen[index] = True
        relevance[index] = _clamp_for_scale(value, scale)
        why[index] = reason

    ranked = [
        RerankedCandidate(
            chunk=chunk,
            relevance=relevance[index],
            why=why[index],
            rerank_rank=0,
        )
        for index, chunk in enumerate(chunks)
    ]
    ranked.sort(key=lambda item: (-item.relevance, -item.chunk.fusion_score, item.chunk.child_id))
    for position, candidate in enumerate(ranked, 1):
        candidate.rerank_rank = position
    return ranked


def fallback_outcome(
    chunks: Sequence[RetrievedChunk],
    model: str,
    keep: int | None = None,
    scale: RelevanceScale = RelevanceScale.ZERO_TO_TEN,
) -> RerankOutcome:
    """Return the fusion order unchanged, flagged as a fallback."""
    ranked = [
        RerankedCandidate(chunk=chunk, relevance=0.0, why=None, rerank_rank=index + 1)
        for index, chunk in enumerate(chunks)
    ]
    if keep is not None and keep > 0:
        ranked = ranked[:keep]
    return RerankOutcome(
        ranked=ranked,
        used_fallback=True,
        model_used=model,
        scale=scale,
    )


class LlmReranker:
    """Reranker that prefers a dedicated endpoint, then a chat judge."""

    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client

    def _require_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("httpx is required for reranking") from exc
        self._client = httpx.AsyncClient(timeout=self.config.rerank_timeout_seconds)
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "HTTP-Referer": self.config.provider_http_referer,
            "X-Title": f"{self.config.provider_title} Rerank",
        }

    async def _dedicated(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        keep: int | None,
    ) -> RerankOutcome:
        considered = list(candidates[: self.config.rerank_dedicated_candidates])
        model = self.config.rerank_model
        documents: list[str] = []
        for chunk in considered:
            prefix = f"{chunk.section_path}\n" if chunk.section_path else ""
            documents.append(truncate_chars(prefix + chunk.child_text, MAX_PASSAGE_CHARS))
        body = {
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": len(considered),
        }
        client = self._require_client()
        response = await client.post(
            self.config.rerank_url,
            json=body,
            headers=self._headers(),
            timeout=DEDICATED_RERANK_TIMEOUT_SECONDS,
        )
        if int(response.status_code) < 200 or int(response.status_code) >= 300:
            raise RuntimeError(f"Rerank endpoint error ({response.status_code}): {response.text[:300]}")
        payload = response.json()
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or not results:
            return fallback_outcome(considered, model, keep, RelevanceScale.ZERO_TO_ONE)
        scores: list[tuple[int, float, str | None]] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            value = item.get("relevance_score", item.get("relevance"))
            if not isinstance(index, int) or index < 0 or index >= len(considered):
                continue
            if not isinstance(value, (int, float)):
                continue
            scores.append((index + 1, float(value), None))
        if not scores:
            return fallback_outcome(considered, model, keep, RelevanceScale.ZERO_TO_ONE)
        ranked = apply_scores(considered, scores, RelevanceScale.ZERO_TO_ONE)
        if keep is not None and keep > 0:
            ranked = ranked[:keep]
        return RerankOutcome(
            ranked=ranked,
            used_fallback=False,
            model_used=model,
            scale=RelevanceScale.ZERO_TO_ONE,
        )

    async def _chat_judge(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        keep: int | None,
    ) -> RerankOutcome:
        considered = list(candidates[: self.config.rerank_max_candidates])
        model = self.config.llm_flash_model
        if not model.strip():
            return fallback_outcome(candidates, "", keep)
        message = build_user_message(query, considered)
        client = self._require_client()
        for attempt in range(2):
            try:
                response = await client.post(
                    self.config.chat_url,
                    json=build_request_body(model, message),
                    headers=self._headers(),
                    timeout=self.config.rerank_timeout_seconds,
                )
            except Exception:
                return fallback_outcome(candidates, model, keep)
            if int(response.status_code) < 200 or int(response.status_code) >= 300:
                return fallback_outcome(candidates, model, keep)
            try:
                payload = response.json()
                content = payload["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty content")
                scores = extract_scores(content)
            except Exception:
                if attempt == 0:
                    message = f"{message}\n\n{STRICT_RETRY_REMINDER}"
                    continue
                return fallback_outcome(candidates, model, keep)
            ranked = apply_scores(considered, scores, RelevanceScale.ZERO_TO_TEN)
            if keep is not None and keep > 0:
                ranked = ranked[:keep]
            return RerankOutcome(
                ranked=ranked,
                used_fallback=False,
                model_used=model,
                scale=RelevanceScale.ZERO_TO_TEN,
            )
        return fallback_outcome(candidates, model, keep)

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        keep: int | None = None,
    ) -> RerankOutcome:
        """Score candidates, falling back to fusion order on any failure."""
        if not candidates:
            return RerankOutcome(
                ranked=[],
                used_fallback=False,
                model_used=self.config.rerank_model,
                scale=(
                    RelevanceScale.ZERO_TO_ONE
                    if self.config.rerank_model.strip()
                    else RelevanceScale.ZERO_TO_TEN
                ),
            )
        if self.config.rerank_model.strip():
            try:
                return await self._dedicated(query, candidates, keep)
            except Exception:
                return fallback_outcome(
                    candidates,
                    self.config.rerank_model,
                    keep,
                    RelevanceScale.ZERO_TO_ONE,
                )
        return await self._chat_judge(query, candidates, keep)


__all__ = [
    "Reranker",
    "LlmReranker",
    "RelevanceScale",
    "RerankOutcome",
    "RerankedCandidate",
    "parse_candidate_number",
    "clamp_relevance",
    "extract_scores",
    "extract_json_object",
    "json_objects",
    "tolerate_trailing_commas",
    "truncate_chars",
    "format_passage",
    "build_user_message",
    "build_request_body",
    "apply_scores",
    "fallback_outcome",
    "RERANK_SYSTEM_PROMPT",
    "STRICT_RETRY_REMINDER",
    "MAX_CANDIDATES",
    "MAX_PASSAGE_CHARS",
]
