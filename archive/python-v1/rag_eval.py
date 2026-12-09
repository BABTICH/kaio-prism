"""
Evaluation harness for PRISM RAG.

Purpose
───────
Every tuning constant in this system - ``_RRF_K = 60``, ``top_k = 5``, the
6 000-token context budget, the 600/150 parent-child sizes, the 20-token child
overlap, and now ``n_variants`` and the agentic route - is currently an
unfalsifiable guess. This module turns them into measurements.

It is a development and CI tool. Nothing in the production request path imports
it, and RAGAS is an optional dependency: the retrieval metrics run with no extra
packages and no LLM calls at all.

Two layers
──────────
**Retrieval metrics (free, deterministic, no LLM).** hit-rate@k, source recall
and MRR, computed by substring matching against phrases a human copied out of
the source document. Run these on every commit - they are fast, cost nothing,
and catch the regressions that matter most.

**Abstention accuracy (free).** PRISM's central claim is that it says "I don't
know" instead of guessing. No RAGAS metric measures that, so this harness does:
golden cases marked ``unanswerable`` must come back with ``source_found=False``,
and answerable ones must not. A retrieval change that improves hit-rate while
destroying abstention accuracy is a regression, and only this number shows it.

**Generation metrics (optional, costs LLM calls).** RAGAS faithfulness, context
precision/recall and response relevancy, for when a generation callback is
supplied. Requires ``pip install ragas langchain-openai``.

Why substrings rather than chunk IDs
────────────────────────────────────
Golden sets keyed on chunk ``_id`` break on every re-ingest, because chunk
indices are assigned at ingestion time. A distinctive sentence copied from the
textbook survives re-chunking, re-embedding and model swaps, so the golden set
stays valid for as long as the source document does. It is also authorable by a
subject-matter expert with no knowledge of the pipeline.

Usage
─────
    python rag_eval.py --golden goldens.json --module-id 65f... \\
        --configs baseline,fusion,agent

The comparison table is the point: it tells you whether RAG-Fusion and the
agentic loop earn their extra cost on *your* corpus, rather than on the
benchmark someone else published.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import statistics
import time
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Sequence

logger = logging.getLogger(__name__)

# Generation callback: (question, context_chunks) -> answer text.
GenerateFn = Callable[[str, List[str]], Awaitable[str]]


# ── Golden set ───────────────────────────────────────────────────────────────


class GoldenCase(NamedTuple):
    """One evaluation question.

    id
        Stable identifier, used to name regressions in CI output.
    question
        The query exactly as a user would type it.
    expected_sources
        Distinctive phrases from the source document that correct retrieval must
        surface. Matched as normalised substrings, so copy a sentence rather
        than paraphrasing it.
    reference
        Expected answer text. Only needed for the RAGAS layer.
    unanswerable
        True if the corpus genuinely does not contain the answer. These cases
        measure abstention: the system must report ``source_found=False``.
    multi_hop
        True if answering requires combining two or more lookups. Needed to
        evaluate the agentic route - without multi-hop cases in the golden set
        you cannot tell whether the loop helps or merely costs more.
    """

    id: str
    question: str
    expected_sources: List[str]
    reference: Optional[str] = None
    unanswerable: bool = False
    multi_hop: bool = False


def load_golden_set(path: str) -> List[GoldenCase]:
    """Load a golden set from JSON. See ``goldens.example.json`` for the schema."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)

    cases_raw = raw["cases"] if isinstance(raw, dict) else raw
    cases: List[GoldenCase] = []

    for index, item in enumerate(cases_raw):
        case = GoldenCase(
            id=str(item.get("id", f"case-{index:03d}")),
            question=item["question"],
            expected_sources=list(item.get("expected_sources", [])),
            reference=item.get("reference"),
            unanswerable=bool(item.get("unanswerable", False)),
            multi_hop=bool(item.get("multi_hop", False)),
        )
        if not case.unanswerable and not case.expected_sources:
            raise ValueError(
                f"case {case.id!r}: answerable cases need at least one entry in "
                "expected_sources, otherwise retrieval cannot be scored"
            )
        cases.append(case)

    return cases


# ── Text matching ────────────────────────────────────────────────────────────

_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Lowercase and collapse whitespace for tolerant substring matching.

    PDF extraction introduces line breaks and doubled spaces mid-sentence, so a
    phrase copied from the rendered document rarely matches the extracted text
    byte for byte. Normalising both sides makes the golden set authorable by
    someone reading the PDF rather than the database.
    """
    return _WHITESPACE.sub(" ", text).strip().lower()


def _first_matching_rank(chunks: Sequence[str], phrases: Sequence[str]) -> Optional[int]:
    """1-based rank of the first chunk containing any phrase, or None."""
    wanted = [_normalise(phrase) for phrase in phrases if phrase.strip()]
    if not wanted:
        return None
    for rank, chunk in enumerate(chunks, start=1):
        haystack = _normalise(chunk)
        if any(phrase in haystack for phrase in wanted):
            return rank
    return None


def _source_recall(chunks: Sequence[str], phrases: Sequence[str]) -> float:
    """Fraction of expected phrases present anywhere in the retrieved chunks."""
    wanted = [_normalise(phrase) for phrase in phrases if phrase.strip()]
    if not wanted:
        return 0.0
    haystack = " ".join(_normalise(chunk) for chunk in chunks)
    found = sum(1 for phrase in wanted if phrase in haystack)
    return found / len(wanted)


# ── Per-case and aggregate results ───────────────────────────────────────────


class CaseResult(NamedTuple):
    case_id: str
    question: str
    hit: bool
    rank: Optional[int]
    recall: float
    source_found: bool
    graded: bool
    degraded: bool
    abstention_correct: bool
    latency_s: float
    chunk_count: int
    answer: Optional[str] = None
    contexts: Optional[List[str]] = None


class EvalReport(NamedTuple):
    """Aggregate scores for one configuration."""

    config: str
    n_cases: int
    hit_rate: float
    mrr: float
    source_recall: float
    abstention_accuracy: float
    false_abstention_rate: float
    degraded_rate: float
    ungraded_rate: float
    latency_p50: float
    latency_p95: float
    cases: List[CaseResult]
    ragas: Optional[Dict[str, float]] = None

    def summary_row(self) -> str:
        ragas_bit = ""
        if self.ragas:
            ragas_bit = "  " + "  ".join(
                f"{name}={score:.3f}" for name, score in sorted(self.ragas.items())
            )
        return (
            f"{self.config:<10} "
            f"hit@k={self.hit_rate:.3f}  "
            f"mrr={self.mrr:.3f}  "
            f"src_recall={self.source_recall:.3f}  "
            f"abstain={self.abstention_accuracy:.3f}  "
            f"false_abstain={self.false_abstention_rate:.3f}  "
            f"p50={self.latency_p50:.2f}s  "
            f"p95={self.latency_p95:.2f}s"
            f"{ragas_bit}"
        )


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


# ── Retrieval configurations ─────────────────────────────────────────────────


async def _retrieve_baseline(
    question: str, module_id: Optional[str], top_k: int
) -> Any:
    from app.services.rag_service import retrieve_context

    return await retrieve_context(query=question, module_id=module_id, top_k=top_k)


async def _retrieve_fusion(question: str, module_id: Optional[str], top_k: int) -> Any:
    from app.services.rag_service import retrieve_context

    return await retrieve_context(
        query=question, module_id=module_id, top_k=top_k, n_variants=4
    )


async def _retrieve_agent(question: str, module_id: Optional[str], top_k: int) -> Any:
    from app.services.rag_agent import answer_query

    return await answer_query(query=question, module_id=module_id, top_k=top_k)


CONFIGS: Dict[str, Callable[[str, Optional[str], int], Awaitable[Any]]] = {
    "baseline": _retrieve_baseline,
    "fusion": _retrieve_fusion,
    "agent": _retrieve_agent,
}


# ── Core evaluation ──────────────────────────────────────────────────────────


async def evaluate_config(
    config: str,
    cases: Sequence[GoldenCase],
    module_id: Optional[str] = None,
    top_k: int = 5,
    generate: Optional[GenerateFn] = None,
    concurrency: int = 4,
) -> EvalReport:
    """Run *cases* through one retrieval configuration and score the results.

    Cases run concurrently up to *concurrency*. Keep that modest: the point is
    to measure realistic per-query latency, and hammering the embedding and
    grader endpoints in parallel distorts the timings you are trying to read.
    """
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}; choose from {sorted(CONFIGS)}")

    retrieve = CONFIGS[config]
    semaphore = asyncio.Semaphore(concurrency)

    async def run_case(case: GoldenCase) -> CaseResult:
        async with semaphore:
            started = time.perf_counter()
            try:
                result = await retrieve(case.question, module_id, top_k)
            except Exception as exc:
                logger.error("case %s failed under %s: %s", case.id, config, exc)
                return CaseResult(
                    case_id=case.id,
                    question=case.question,
                    hit=False,
                    rank=None,
                    recall=0.0,
                    source_found=False,
                    graded=False,
                    degraded=True,
                    abstention_correct=case.unanswerable,
                    latency_s=time.perf_counter() - started,
                    chunk_count=0,
                )
            latency = time.perf_counter() - started

            chunks = list(result.chunks)
            rank = _first_matching_rank(chunks, case.expected_sources)

            answer: Optional[str] = None
            if generate is not None:
                try:
                    answer = await generate(case.question, chunks)
                except Exception as exc:
                    logger.error("generation failed for case %s: %s", case.id, exc)

            # An unanswerable case is scored on abstention, not on retrieval:
            # returning chunks is fine as long as the system does not claim they
            # constitute a source.
            abstention_correct = (
                (not result.source_found) if case.unanswerable else result.source_found
            )

            return CaseResult(
                case_id=case.id,
                question=case.question,
                hit=rank is not None,
                rank=rank,
                recall=_source_recall(chunks, case.expected_sources),
                source_found=result.source_found,
                graded=result.graded,
                degraded=result.degraded,
                abstention_correct=abstention_correct,
                latency_s=latency,
                chunk_count=len(chunks),
                answer=answer,
                contexts=chunks,
            )

    results = await asyncio.gather(*(run_case(case) for case in cases))

    answerable = [
        result for result, case in zip(results, cases) if not case.unanswerable
    ]
    unanswerable = [
        result for result, case in zip(results, cases) if case.unanswerable
    ]

    hit_rate = (
        sum(1 for r in answerable if r.hit) / len(answerable) if answerable else 0.0
    )
    mrr = (
        sum(1.0 / r.rank for r in answerable if r.rank) / len(answerable)
        if answerable
        else 0.0
    )
    recall = (
        statistics.fmean(r.recall for r in answerable) if answerable else 0.0
    )

    # Two separate abstention numbers, because the failure modes are not
    # symmetric: abstaining when an answer exists is annoying, while claiming a
    # source when none exists is the failure this architecture is built to avoid.
    abstention_accuracy = (
        sum(1 for r in unanswerable if r.abstention_correct) / len(unanswerable)
        if unanswerable
        else float("nan")
    )
    false_abstention_rate = (
        sum(1 for r in answerable if not r.source_found) / len(answerable)
        if answerable
        else 0.0
    )

    latencies = [r.latency_s for r in results]

    report = EvalReport(
        config=config,
        n_cases=len(results),
        hit_rate=hit_rate,
        mrr=mrr,
        source_recall=recall,
        abstention_accuracy=abstention_accuracy,
        false_abstention_rate=false_abstention_rate,
        degraded_rate=sum(1 for r in results if r.degraded) / len(results)
        if results
        else 0.0,
        ungraded_rate=sum(1 for r in results if not r.graded) / len(results)
        if results
        else 0.0,
        latency_p50=_percentile(latencies, 50),
        latency_p95=_percentile(latencies, 95),
        cases=list(results),
    )

    if generate is not None:
        ragas_scores = await run_ragas(cases, report.cases)
        if ragas_scores:
            report = report._replace(ragas=ragas_scores)

    return report


# ── Optional RAGAS layer ─────────────────────────────────────────────────────


async def run_ragas(
    cases: Sequence[GoldenCase],
    results: Sequence[CaseResult],
    model: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    """Score generated answers with RAGAS. Returns None if unavailable.

    RAGAS is an optional dependency and its evaluator runs synchronously, so it
    is offloaded to a thread. The evaluator LLM is pointed at OpenRouter through
    the OpenAI-compatible interface, matching the rest of this system rather
    than requiring a second provider account.

    *model* defaults to ``RAG_UTILITY_MODEL``. Note the judge is then the same
    model as the relevance grader, which biases faithfulness scores in the
    pipeline's favour - a grader and a judge that share a model share their
    blind spots. Pass a different, stronger model here when the numbers are
    going to inform a real decision.
    """
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithoutReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        logger.warning(
            "RAGAS metrics skipped (%s). Install with: "
            "pip install ragas langchain-openai",
            exc,
        )
        return None

    try:
        from app.core.config import settings
        from app.services.rag_service import get_utility_model

        api_key = settings.OPENROUTER_API_KEY
        model = model or get_utility_model()
    except Exception:
        logger.warning("RAGAS metrics skipped: OPENROUTER_API_KEY unavailable")
        return None

    if not model:
        logger.warning(
            "RAGAS metrics skipped: no judge model. Set RAG_UTILITY_MODEL or "
            "pass model= explicitly."
        )
        return None

    rows: List[Dict[str, Any]] = []
    for case, result in zip(cases, results):
        if result.answer is None or case.unanswerable:
            # Unanswerable cases are scored by abstention accuracy above;
            # feeding them to faithfulness would penalise correct refusals.
            continue
        row: Dict[str, Any] = {
            "user_input": case.question,
            "retrieved_contexts": result.contexts or [],
            "response": result.answer,
        }
        if case.reference:
            row["reference"] = case.reference
        rows.append(row)

    if not rows:
        logger.warning("RAGAS metrics skipped: no rows with generated answers")
        return None

    metrics: List[Any] = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]
    if all("reference" in row for row in rows):
        metrics.append(LLMContextRecall())

    def _run() -> Dict[str, float]:
        evaluator = LangchainLLMWrapper(
            ChatOpenAI(
                model=model,
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
                temperature=0.0,
            )
        )
        outcome = evaluate(
            dataset=EvaluationDataset.from_list(rows),
            metrics=metrics,
            llm=evaluator,
        )
        return {
            key: float(value)
            for key, value in dict(outcome).items()
            if isinstance(value, (int, float))
        }

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        return None


# ── Comparison ───────────────────────────────────────────────────────────────


async def run_matrix(
    cases: Sequence[GoldenCase],
    configs: Sequence[str],
    module_id: Optional[str] = None,
    top_k: int = 5,
    generate: Optional[GenerateFn] = None,
) -> List[EvalReport]:
    """Evaluate several configurations over the same golden set, sequentially.

    Sequential on purpose: running configurations concurrently would have them
    competing for the same rate-limited endpoints, making the latency numbers -
    the whole basis for deciding whether fusion and the agent are worth their
    cost - meaningless.
    """
    reports: List[EvalReport] = []
    for config in configs:
        logger.info("Evaluating config=%s over %d cases", config, len(cases))
        reports.append(
            await evaluate_config(
                config=config,
                cases=cases,
                module_id=module_id,
                top_k=top_k,
                generate=generate,
            )
        )
    return reports


def print_report(reports: Sequence[EvalReport], show_failures: bool = True) -> None:
    print("\n" + "=" * 100)
    print("PRISM RAG evaluation")
    print("=" * 100)
    for report in reports:
        print(report.summary_row())

    if not show_failures:
        return

    for report in reports:
        misses = [case for case in report.cases if not case.hit]
        if not misses:
            continue
        print(f"\n  {report.config}: {len(misses)} retrieval miss(es)")
        for case in misses[:10]:
            flags = []
            if case.degraded:
                flags.append("degraded")
            if not case.graded:
                flags.append("ungraded")
            if not case.source_found:
                flags.append("abstained")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            print(f"    - {case.case_id}: {case.question[:70]}{suffix}")


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PRISM RAG retrieval.")
    parser.add_argument("--golden", required=True, help="path to golden set JSON")
    parser.add_argument("--module-id", default=None, help="scope retrieval to a module")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--configs",
        default="baseline",
        help=f"comma-separated, from: {','.join(sorted(CONFIGS))}",
    )
    parser.add_argument("--json-out", default=None, help="write full results here")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cases = load_golden_set(args.golden)
    configs = [name.strip() for name in args.configs.split(",") if name.strip()]

    reports = asyncio.run(
        run_matrix(
            cases=cases,
            configs=configs,
            module_id=args.module_id,
            top_k=args.top_k,
        )
    )

    print_report(reports)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(
                [
                    {
                        **report._asdict(),
                        "cases": [case._asdict() for case in report.cases],
                    }
                    for report in reports
                ],
                handle,
                indent=2,
            )
        print(f"\nFull results written to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
