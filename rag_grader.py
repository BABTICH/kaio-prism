"""
Corrective-RAG relevance grader for MedCore.

After the hybrid retrieval step (BM25 + vector → RRF) returns a ranked list of
candidate **child** chunks, this module scores each chunk for relevance to the
user's query using a fast, non-streaming Flash model call via OpenRouter.

Design decisions
────────────────
* Grades the child chunk, not the expanded parent.  The child is what actually
  matched retrieval, and at ~600 chars it fits the grader's input budget whole -
  grading a ~2 400-char parent meant the tail of every full-size section was
  invisible to the relevance decision.  Grading before expansion also means only
  surviving chunks trigger a parent fetch.
* One grader call per chunk, all fired in parallel with asyncio.gather.
* The grader prompt is intentionally minimal: the model must reply with exactly
  one word - "relevant" or "irrelevant".  This keeps latency and cost minimal
  (≈ 1–3 output tokens per chunk).
* On any failure (network error, unexpected output, timeout) the grader
  defaults to KEEP the chunk (fail-open) - we prefer a slightly noisy context
  over silently dropping a possibly useful chunk.  Failures are *reported* via
  ``GradeResult.graded`` so callers can tell "the grader passed everything" from
  "the grader never ran".
* The model id is supplied by the caller, not chosen here.  This is an internal
  quality gate that runs once per chunk, so it should be pointed at a cheap
  model, but which one is a deployment decision - see ``RAG_UTILITY_MODEL`` in
  rag_service.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, NamedTuple, Optional

import httpx

logger = logging.getLogger(__name__)

# Maximum seconds to wait for a single grader call.
_GRADER_TIMEOUT = 8.0

# Safety cap on grader input.  Child chunks target ~600 chars so this never
# truncates in practice; it only bounds the damage from an oversized chunk.
_GRADER_MAX_CHARS = 4_000

_GRADER_SYSTEM = (
    "You are a strict medical-content relevance grader. "
    "You will receive a QUESTION and a TEXT CHUNK from a medical textbook. "
    "Your sole job is to decide whether the chunk contains information that "
    "would help answer the question. "
    "Reply with exactly one word: 'relevant' or 'irrelevant'. "
    "Do not add any explanation, punctuation, or other text."
)


class GradeResult(NamedTuple):
    """Outcome of grading a batch of chunks.

    keep
        One flag per input chunk, in input order.  True = pass to the LLM.
        Chunks whose grader call errored are flagged True (fail-open).
    graded
        Every chunk received a real verdict.  False means at least one call
        errored and was failed open, so ``keep`` is not a trustworthy relevance
        signal and the caller should treat the context as unverified.
    """

    keep: List[bool]
    graded: bool


async def _grade_single_chunk(
    query: str,
    chunk: str,
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    model: str,
) -> Optional[bool]:
    """
    Ask the grader LLM whether *chunk* is relevant to *query*.

    Returns True  → relevant
    Returns False → irrelevant
    Returns None  → the grader errored and returned no verdict

    None is distinct from True on purpose.  The caller still keeps the chunk
    (fail-open), but collapsing the two here would make a dead grader
    indistinguishable from a grader that approved everything.
    """
    user_content = f"QUESTION: {query}\n\nTEXT CHUNK:\n{chunk[:_GRADER_MAX_CHARS]}"

    payload = {
        "model": model,
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": False,
        "messages": [
            {"role": "system", "content": _GRADER_SYSTEM},
            {"role": "user", "content": user_content},
        ],
    }

    try:
        resp = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://medcore.app",
                "X-Title": "MedCore",
            },
            json=payload,
            timeout=_GRADER_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        verdict = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
            .lower()
        )
        is_relevant = verdict.startswith("relevant")
        logger.debug(
            "Grader verdict='%s' relevant=%s chunk_preview='%.60s'",
            verdict,
            is_relevant,
            chunk,
        )
        return is_relevant
    except Exception as exc:
        # No verdict. The caller fails open, but records that grading did not run.
        logger.warning("Grader call failed (chunk kept by default): %s", exc)
        return None


async def grade_chunks(
    query: str,
    chunks: List[str],
    api_key: str,
    model: str,
    base_url: str = "https://openrouter.ai/api/v1",
) -> GradeResult:
    """
    Grade a list of candidate chunks for relevance to *query*.

    *model* is the instruct model id to grade with. It is required rather than
    defaulted so that no model choice is buried in this module - the caller
    resolves it from configuration.

    All chunks are graded in parallel.

    Returns a :class:`GradeResult` - a keep-flag per input chunk plus whether
    grading actually completed.  Returning flags rather than filtered text lets
    the caller filter whatever it holds (retrieval dicts, not just strings) and
    keeps rank order in the caller's hands.
    """
    if not chunks:
        return GradeResult(keep=[], graded=True)

    async with httpx.AsyncClient() as client:
        tasks = [
            _grade_single_chunk(query, chunk, client, api_key, base_url, model)
            for chunk in chunks
        ]
        verdicts = await asyncio.gather(*tasks)

    # None (grader errored) counts as keep, but not as graded.
    keep = [verdict is not False for verdict in verdicts]
    errored = sum(1 for verdict in verdicts if verdict is None)

    logger.info(
        "Grader: %d/%d chunks passed (%d errored) for query='%.80s'",
        sum(keep),
        len(chunks),
        errored,
        query,
    )
    return GradeResult(keep=keep, graded=errored == 0)
