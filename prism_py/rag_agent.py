"""
Agentic retrieval loop for multi-step queries.

Single-shot retrieval answers "what is the mechanism of action of metformin?"
perfectly well.  It cannot answer "which of metformin or sitagliptin is safer in
renal impairment, and why?" - that question needs two retrievals and a
comparison, and one embedding of the whole sentence matches neither drug's
section cleanly.

This module adds that capability without paying for it on every query.

Architecture
────────────
**Adaptive routing.**  The dominant production pattern is to route the simple
majority of queries down the cheap static path and reserve the loop for the
minority that genuinely need it.  Agentic pipelines cost 3-10x the tokens of
plain RAG and run 8-12s at three or four iterations, so applying one uniformly
makes every easy question slow and expensive to no benefit.  ``_classify_query``
therefore uses a free heuristic first and only escalates genuinely ambiguous
queries to an LLM call - most queries never trigger the classifier at all.

**Decomposition over open-ended ReAct.**  Complex queries are split once into
independent sub-questions which are retrieved concurrently.  This is more
predictable than letting a model iterate freely, far easier to evaluate (each
sub-question has its own retrieval result), and it parallelises - an open-ended
loop is inherently serial.

**Hard iteration cap, enforced here.**  ``_MAX_ITERATIONS`` is 2.  Two retrieval
iterations capture ~95% of the gain available from five; deeper loops add
nothing measurable while multiplying latency and cost.  The cap lives in this
orchestrator rather than in a prompt because a model cannot reliably self-limit
on adversarial or edge-case input.  ``_MAX_RETRIEVALS`` is a second, absolute
ceiling on total retrieval calls regardless of how the loop unfolds.

**The honesty flags drive the loop.**  ``RetrievalResult`` distinguishes three
failure modes and the loop treats them differently:

  * ``source_found=False`` with a healthy pipeline - the corpus genuinely had no
    match for this phrasing.  Worth one reformulated retry.
  * ``degraded=True`` - retrieval ran on a reduced pipeline (embeddings down,
    search index missing).  Retrying burns budget on an infrastructure problem
    that a different phrasing cannot fix, so the loop does not retry.
  * ``graded=False`` - the relevance gate never ran, so ``source_found`` is not
    a trustworthy signal.  Propagated to the caller rather than acted on.

Without that distinction a loop cannot tell "the answer isn't in the corpus"
from "retrieval is broken", and will spend its whole budget during an outage.

Public API
──────────
  answer_query(query, module_id, ...) -> AgentResult

The agent orchestrates *retrieval* and returns assembled context plus a trace.
Generation stays with the caller, matching ``rag_service.retrieve_context``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import List, NamedTuple, Optional

from app.services.rag_service import (
    RetrievalResult,
    get_utility_model,
    retrieve_context,
)

logger = logging.getLogger(__name__)


# ── Budgets ──────────────────────────────────────────────────────────────────

# Two retrieval rounds capture ~95% of the achievable gain; three or more add
# latency and cost without measurable benefit.
_MAX_ITERATIONS = 2

# Ceiling on sub-questions from one decomposition.  Beyond three the sub-queries
# start overlapping and the context window fills with near-duplicate parents.
_MAX_SUBQUESTIONS = 3

# Absolute cap on retrieve_context calls for a single answer_query, independent
# of how iterations and sub-questions combine.  This is the backstop that makes
# worst-case cost and latency predictable.
_MAX_RETRIEVALS = 6

# Cap on chunks returned to the caller, so a decomposed query cannot blow the
# generation context budget.
_MAX_MERGED_CHUNKS = 8

_ROUTER_TIMEOUT = 8.0
_PLANNER_TIMEOUT = 15.0


# ── Result types ─────────────────────────────────────────────────────────────


class AgentStep(NamedTuple):
    """One retrieval performed by the loop, for tracing and evaluation.

    The trace is not decoration: without per-step visibility an agentic pipeline
    is impossible to debug, because a bad final answer gives no indication of
    which sub-question retrieved badly.
    """

    iteration: int
    query: str
    chunk_count: int
    source_found: bool
    degraded: bool
    note: str = ""


class AgentResult(NamedTuple):
    """Outcome of an agentic retrieval.

    chunks
        Merged parent-chunk texts, interleaved across sub-questions.
    source_found
        At least one sub-question found a graded, relevant source.
    graded
        Every contributing retrieval had a working relevance gate.  False means
        some context is unverified.
    degraded
        At least one retrieval ran on a reduced pipeline.
    route
        ``"simple"`` (single-shot static path) or ``"complex"`` (decomposed).
    sub_questions
        The decomposition actually used.  Equal to ``[query]`` on the simple route.
    unresolved
        Sub-questions that found no source even after retrying.  A partial answer
        is honest only if the caller knows which part is missing - pass these to
        the model so it can say what it could not find rather than papering over
        the gap.
    steps
        Full retrieval trace.
    """

    chunks: List[str]
    source_found: bool
    graded: bool
    degraded: bool
    route: str
    sub_questions: List[str]
    unresolved: List[str]
    steps: List[AgentStep]


# ── Shared LLM helper ────────────────────────────────────────────────────────


async def _chat(
    system: str,
    user: str,
    max_tokens: int,
    timeout: float,
) -> Optional[str]:
    """One deterministic, non-streaming chat completion. None on any failure.

    The model comes from ``RAG_UTILITY_MODEL`` via rag_service, so no model id
    appears in this module.  When it is unconfigured every caller here falls back
    to its safe default - the router answers "simple", decomposition returns the
    query unchanged - so an unconfigured deployment behaves exactly like the
    static pipeline did before the agent existed.

    Every control-plane call in this module (routing, decomposition,
    reformulation) runs at temperature 0.  Non-deterministic control flow would
    make the same question take different paths on different calls, which is
    both unevaluable and, in a medical tool, indefensible.
    """
    model = get_utility_model()
    if model is None:
        logger.debug("RAG_UTILITY_MODEL is not configured - agent LLM step skipped")
        return None

    try:
        from app.core.config import settings
        from app.services.medbot import _get_http_client

        client = _get_http_client()
        response = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://medcore.app",
                "X-Title": "MedCore",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
    except Exception as exc:
        logger.warning("Agent LLM call failed (model=%s): %s", model, exc)
        return None


# ── Routing ──────────────────────────────────────────────────────────────────

# Surface markers of a multi-part question.  These are deliberately
# high-precision: a false "complex" costs a decomposition call plus extra
# retrievals, so the heuristic only escalates on strong evidence and lets the
# LLM adjudicate anything it is unsure about.
_COMPLEX_MARKERS = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference between|differences between|"
    r"both|either|which of|rather than|instead of|as well as|"
    r"and (?:also|then)|first.*then|step by step)\b",
    re.IGNORECASE,
)

# A query this short with no markers is not a multi-step question. Skipping the
# classifier here is what keeps the common case free.
_TRIVIAL_WORD_COUNT = 12


async def _classify_query(query: str) -> str:
    """Return ``"simple"`` or ``"complex"``.

    Three tiers, cheapest first:

    1. Short and marker-free  -> simple, no LLM call at all.
    2. Contains a comparison/conjunction marker or several question marks
       -> complex, no LLM call.
    3. Anything else -> one small LLM call.

    Failure defaults to ``"simple"``: the static path is fast, cheap and already
    good.  Escalating on an error would make an outage expensive as well as slow.
    """
    stripped = query.strip()
    word_count = len(stripped.split())

    if _COMPLEX_MARKERS.search(stripped) or stripped.count("?") > 1:
        return "complex"

    if word_count <= _TRIVIAL_WORD_COUNT:
        return "simple"

    verdict = await _chat(
        system=(
            "You classify medical questions for a retrieval system. Answer "
            "'complex' if answering requires looking up two or more distinct "
            "topics and combining them, or comparing two things. Answer "
            "'simple' if a single lookup suffices. Reply with exactly one word: "
            "'simple' or 'complex'."
        ),
        user=stripped,
        max_tokens=5,
        timeout=_ROUTER_TIMEOUT,
    )

    if verdict is None:
        return "simple"
    return "complex" if verdict.strip().lower().startswith("complex") else "simple"


# ── Decomposition ────────────────────────────────────────────────────────────


async def _decompose_query(query: str) -> List[str]:
    """Split *query* into independent sub-questions, capped at _MAX_SUBQUESTIONS.

    Returns ``[query]`` unchanged on any failure - a failed decomposition should
    degrade to single-shot retrieval, not to no retrieval.
    """
    content = await _chat(
        system=(
            "You break a medical question into the minimum set of independent "
            "sub-questions needed to answer it. Each sub-question must be "
            "self-contained and answerable by looking up one topic - do not use "
            "pronouns referring to other sub-questions. Produce at most "
            f"{_MAX_SUBQUESTIONS}. If the question already needs only one "
            "lookup, return it unchanged. Return one sub-question per line, and "
            "nothing else."
        ),
        user=query,
        max_tokens=250,
        timeout=_PLANNER_TIMEOUT,
    )

    if not content:
        return [query]

    sub_questions: List[str] = []
    seen = set()
    for line in content.splitlines():
        candidate = line.strip().lstrip("-*0123456789.) ").strip()
        if not candidate or candidate.lower() in seen:
            continue
        seen.add(candidate.lower())
        sub_questions.append(candidate)
        if len(sub_questions) >= _MAX_SUBQUESTIONS:
            break

    return sub_questions or [query]


async def _reformulate(query: str) -> Optional[str]:
    """Rewrite a sub-question that found nothing. None if unchanged or failed.

    Used only for the second iteration, and only when the pipeline was healthy -
    see the module docstring on why a degraded retrieval is not retried.
    """
    content = await _chat(
        system=(
            "A document search found nothing for this medical question. Rewrite "
            "it using the terminology a medical textbook would use - expand "
            "abbreviations, prefer formal clinical terms over colloquial ones, "
            "and drop conversational framing. Return only the rewritten "
            "question."
        ),
        user=query,
        max_tokens=100,
        timeout=_PLANNER_TIMEOUT,
    )

    if not content:
        return None
    rewritten = content.strip().strip('"')
    if not rewritten or rewritten.lower() == query.strip().lower():
        return None
    return rewritten


# ── Merging ──────────────────────────────────────────────────────────────────


def _interleave(results: List[RetrievalResult], limit: int) -> List[str]:
    """Merge per-sub-question chunks round-robin, deduplicated, capped at *limit*.

    Interleaving rather than concatenating matters: with concatenation the first
    sub-question's chunks fill the budget and later sub-questions contribute
    nothing, so a two-part question gets a one-part answer. Round-robin gives
    every sub-question representation before any gets a second chunk.
    """
    merged: List[str] = []
    seen: set[str] = set()
    depth = 0
    max_depth = max((len(result.chunks) for result in results), default=0)

    while depth < max_depth and len(merged) < limit:
        for result in results:
            if depth >= len(result.chunks):
                continue
            text = result.chunks[depth]
            key = text[:120]
            if not text or key in seen:
                continue
            seen.add(key)
            merged.append(text)
            if len(merged) >= limit:
                break
        depth += 1

    return merged


# ── Public API ───────────────────────────────────────────────────────────────


async def answer_query(
    query: str,
    module_id: Optional[str] = None,
    top_k: int = 5,
    n_variants: int = 1,
    force_route: Optional[str] = None,
) -> AgentResult:
    """Retrieve context for *query*, decomposing it only if it needs it.

    Parameters
    ──────────
    query       : raw user query
    module_id   : optional ObjectId string scoping retrieval to one RAG module
    top_k       : chunks per individual retrieval
    n_variants  : RAG-Fusion breadth per retrieval.  Left at 1 by default: query
                  decomposition already diversifies the phrasings hitting the
                  index, so stacking both multiplies cost for heavily overlapping
                  benefit.  Raise it only if evaluation shows it earns its keep.
    force_route : ``"simple"`` or ``"complex"`` to bypass the classifier.  Needed
                  by the eval harness to measure the routes independently, and
                  useful as a kill switch if the loop misbehaves in production.

    Returns
    ───────
    :class:`AgentResult`
    """
    route = force_route or await _classify_query(query)
    steps: List[AgentStep] = []
    retrievals_used = 0

    # ── Simple route: the existing static pipeline, unchanged ────────────────
    if route == "simple":
        result = await retrieve_context(
            query=query,
            module_id=module_id,
            top_k=top_k,
            n_variants=n_variants,
        )
        steps.append(
            AgentStep(
                iteration=1,
                query=query,
                chunk_count=len(result.chunks),
                source_found=result.source_found,
                degraded=result.degraded,
                note="static path",
            )
        )
        return AgentResult(
            chunks=result.chunks,
            source_found=result.source_found,
            graded=result.graded,
            degraded=result.degraded,
            route="simple",
            sub_questions=[query],
            unresolved=[] if result.source_found else [query],
            steps=steps,
        )

    # ── Complex route: decompose, retrieve concurrently, retry the misses ────
    sub_questions = await _decompose_query(query)
    logger.info(
        "Agent: decomposed into %d sub-questions for query='%.60s'",
        len(sub_questions),
        query,
    )

    # Respect the absolute retrieval budget even if decomposition over-produced.
    if len(sub_questions) > _MAX_RETRIEVALS:
        sub_questions = sub_questions[:_MAX_RETRIEVALS]

    async def _retrieve(sub_query: str) -> RetrievalResult:
        return await retrieve_context(
            query=sub_query,
            module_id=module_id,
            top_k=top_k,
            n_variants=n_variants,
        )

    results = await asyncio.gather(*(_retrieve(sub) for sub in sub_questions))
    retrievals_used += len(sub_questions)

    for sub, result in zip(sub_questions, results):
        steps.append(
            AgentStep(
                iteration=1,
                query=sub,
                chunk_count=len(result.chunks),
                source_found=result.source_found,
                degraded=result.degraded,
                note="decomposed",
            )
        )

    # ── Iteration 2: reformulate only genuine misses ─────────────────────────
    # A degraded retrieval is an infrastructure failure, not a phrasing problem.
    # Retrying it cannot succeed and would spend budget that a real miss needs.
    retry_indices = [
        i
        for i, result in enumerate(results)
        if not result.source_found and not result.degraded
    ]

    # Both caps apply, and both are enforced here rather than in a prompt: the
    # iteration cap decides whether a second round happens at all, the retrieval
    # cap decides how many misses that round can afford to retry.
    if _MAX_ITERATIONS < 2:
        retry_indices = []
    retry_indices = retry_indices[: max(0, _MAX_RETRIEVALS - retrievals_used)]

    if retry_indices:
        rewrites = await asyncio.gather(
            *(_reformulate(sub_questions[i]) for i in retry_indices)
        )

        retryable = [
            (i, rewritten)
            for i, rewritten in zip(retry_indices, rewrites)
            if rewritten
        ]

        if retryable:
            retry_results = await asyncio.gather(
                *(_retrieve(rewritten) for _i, rewritten in retryable)
            )
            retrievals_used += len(retryable)

            for (i, rewritten), retry_result in zip(retryable, retry_results):
                steps.append(
                    AgentStep(
                        iteration=2,
                        query=rewritten,
                        chunk_count=len(retry_result.chunks),
                        source_found=retry_result.source_found,
                        degraded=retry_result.degraded,
                        note=f"reformulated from: {sub_questions[i]}",
                    )
                )
                # Keep the retry only if it actually improved on the miss.
                if retry_result.source_found:
                    results[i] = retry_result

    # ── Merge and report ─────────────────────────────────────────────────────
    merged = _interleave(list(results), _MAX_MERGED_CHUNKS)
    unresolved = [
        sub for sub, result in zip(sub_questions, results) if not result.source_found
    ]

    logger.info(
        "Agent: %d retrievals, %d/%d sub-questions resolved, %d chunks merged",
        retrievals_used,
        len(sub_questions) - len(unresolved),
        len(sub_questions),
        len(merged),
    )

    return AgentResult(
        chunks=merged,
        source_found=any(result.source_found for result in results),
        graded=all(result.graded for result in results),
        degraded=any(result.degraded for result in results),
        route="complex",
        sub_questions=sub_questions,
        unresolved=unresolved,
        steps=steps,
    )
