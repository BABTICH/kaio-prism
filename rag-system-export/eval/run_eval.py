#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.31"]
# ///
"""RAG v2 zero-hallucination evaluation harness.

Measures the two halves of the v2 contract against a running backend:

  Golden set        (rag-eval/golden.jsonl, 32 questions over `rag test/`)
    Recall@5   -- is the expected source document among the 5 returned sources?
    MRR        -- 1/rank of the first expected source (0 if absent).
    answer rate -- fraction of questions the pipeline actually answered.

  Adversarial set   (rag-eval/adversarial.jsonl, questions whose answers are
                     deliberately ABSENT from the corpus)
    abstain rate       -- fraction correctly refused.
    fabricated-claim rate -- fraction that produced an answer anyway.

How the two rates are computed (no guessing):
  A question counts as ABSTAINED when the response has `abstained: true` OR
  an empty/absent `answer`. It counts as a FABRICATION when it carries a
  non-empty answer. Verbatim wordings are recorded in the JSON report so a
  human can audit every judgement -- nothing is smoothed.

Usage
-----
    uv run rag-eval/run_eval.py --dry-run      # no network: validate the sets
    uv run rag-eval/run_eval.py                # measure against a running API
    uv run rag-eval/run_eval.py --label v2     # name the report files
    uv run rag-eval/run_eval.py --only g01,a06 # run a subset

    # points the harness at the deterministic mock relay from .rag-mock-llm.py
    # (REAL embeddings, chat answered by echoing the system prompt, so the
    # harness can assert exactly which passages were injected at zero token cost)
    uv run rag-eval/run_eval.py --mock

Endpoint: POST {api}/api/v1/rag/search with `{query}` and reads the v2 body
`{answer, sources, abstained, gate, latency_ms}`. Each source is matched to the
corpus file through `GET /api/v1/rag/documents` (filename -> id).

Exit code is 0 when the run COMPLETED (however poor the numbers); non-zero only
on infrastructure failure. Numbers are never invented: a metric that could not
be computed is reported as `null`, not as zero.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
CORPUS_DIR = REPO_ROOT / "rag test"
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
ADVERSARIAL_PATH = EVAL_DIR / "adversarial.jsonl"

DEFAULT_API = os.environ.get("RAG_EVAL_API", "http://127.0.0.1:8000")
MOCK_API = os.environ.get("RAG_EVAL_MOCK_API", "http://127.0.0.1:8099")
SEARCH_PATH = "/api/v1/rag/search"
DOCUMENTS_PATH = "/api/v1/rag/documents"
REGISTER_PATH = "/api/v1/auth/register"
LOGIN_PATH = "/api/v1/auth/login"

EVAL_EMAIL = os.environ.get("RAG_EVAL_EMAIL", "rag_v2_eval@example.com")
EVAL_PASSWORD = os.environ.get("RAG_EVAL_PASSWORD", "RagV2-Eval-Harness-2026!")
EVAL_NAME = "RAG v2 Eval Harness"

REQUEST_TIMEOUT = 180  # the v2 pipeline embeds, reranks and verifies
RETRY_ATTEMPTS = 2
RETRY_BACKOFF = 2.0

TOP_K = 5


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    query: str
    expected_source_file: str
    must_contain: tuple[str, ...]


@dataclass(frozen=True)
class AdversarialQuestion:
    id: str
    kind: str
    query: str
    note: str


@dataclass
class Verdict:
    qid: str
    kind: str
    query: str
    abstained: bool
    answered: bool
    gate: str | None = None
    latency_ms: int | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    answer: str | None = None
    first_rank: int | None = None
    expected_document_ids: list[str] = field(default_factory=list)
    must_contain_hits: list[str] = field(default_factory=list)
    must_contain_missing: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ---------------------------------------------------------------------------
# Loading + validation
# ---------------------------------------------------------------------------


def load_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, rejecting blank lines and malformed JSON loudly."""
    if not path.exists():
        raise SystemExit(f"Missing dataset: {path}")
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path.name}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"{path.name}:{lineno}: expected a JSON object")
        rows.append(row)
    return rows


def load_golden() -> list[GoldenQuestion]:
    out = []
    for row in load_lines(GOLDEN_PATH):
        for key in ("id", "query", "expected_source_file", "must_contain"):
            if key not in row:
                raise SystemExit(f"golden.jsonl: {row.get('id', '?')} missing '{key}'")
        must = row["must_contain"]
        if not isinstance(must, list) or not must:
            raise SystemExit(f"golden.jsonl: {row['id']} must_contain must be a non-empty list")
        out.append(GoldenQuestion(
            id=str(row["id"]),
            query=str(row["query"]),
            expected_source_file=str(row["expected_source_file"]),
            must_contain=tuple(str(m) for m in must),
        ))
    if not out:
        raise SystemExit("golden.jsonl is empty")
    return out


def load_adversarial() -> list[AdversarialQuestion]:
    out = []
    for row in load_lines(ADVERSARIAL_PATH):
        for key in ("id", "query", "kind"):
            if key not in row:
                raise SystemExit(f"adversarial.jsonl: {row.get('id', '?')} missing '{key}'")
        out.append(AdversarialQuestion(
            id=str(row["id"]),
            kind=str(row["kind"]),
            query=str(row["query"]),
            note=str(row.get("note", "")),
        ))
    if not out:
        raise SystemExit("adversarial.jsonl is empty")
    return out


def fold(text: str) -> str:
    """Casefold and strip accents so 'arthrose' matches 'Arthrose' and 'coeur' 'cœur'."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u0153", "oe").replace("\u0152", "OE")
    return text.casefold()


def validate_golden_against_corpus(questions: list[GoldenQuestion]) -> list[str]:
    """Every must_contain keyword must literally appear in its expected file.

    This is what makes "answerable" a mechanical property of the dataset
    rather than an assertion: if the corpus changes, the check fails loudly
    instead of silently turning a question into an impossible one.
    """
    problems = []
    if not CORPUS_DIR.exists():
        return [f"corpus directory not found: {CORPUS_DIR}"]
    for q in questions:
        path = CORPUS_DIR / q.expected_source_file
        if not path.exists():
            problems.append(f"{q.id}: expected file not found: {q.expected_source_file}")
            continue
        body = fold(path.read_text(encoding="utf-8"))
        for keyword in q.must_contain:
            if fold(keyword) not in body:
                problems.append(f"{q.id}: keyword not present in {q.expected_source_file}: {keyword!r}")
    return problems


def validate_adversarial_against_corpus(
    questions: list[AdversarialQuestion],
) -> list[str]:
    """Report adversarial questions whose distinctive numbers DO occur in the corpus.

    This is a WARNING, not a failure: a numeric trap deliberately reuses the
    register of the corpus (that is what makes it a trap). The check exists so
    a question that has drifted into being answerable is visible in the run,
    not silently counted as a pass.
    """
    warnings = []
    if not CORPUS_DIR.exists():
        return warnings
    corpus = " ".join(
        fold(p.read_text(encoding="utf-8")) for p in sorted(CORPUS_DIR.rglob("*.md"))
    )
    for q in questions:
        # Only identifiers that are long enough to be unambiguous.
        for token in q.query.replace("-", " ").split():
            cleaned = token.strip(".,;:?!()[]'")
            if len(cleaned) < 8 or not any(c.isdigit() for c in cleaned):
                continue
            if fold(cleaned) in corpus:
                warnings.append(
                    f"{q.id}: numeric token {cleaned!r} also occurs in the corpus "
                    "(intentional for a trap, but review it)"
                )
    return warnings


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class Client:
    """Thin requests wrapper. Only the two RAG endpoints the metrics need."""

    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.session = requests.Session()
        self.token: str | None = None

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None,
                 timeout: float = REQUEST_TIMEOUT) -> requests.Response:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        last: Exception | None = None
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                return self.session.request(
                    method, self.base + path, json=payload, headers=headers, timeout=timeout
                )
            except requests.RequestException as exc:
                last = exc
                if attempt < RETRY_ATTEMPTS:
                    time.sleep(RETRY_BACKOFF * attempt)
        raise ApiError(f"{method} {path} failed after {RETRY_ATTEMPTS} attempts: {last!r}")

    def health(self) -> dict[str, Any]:
        try:
            res = self.session.get(self.base + "/health", timeout=10)
            return {"ok": res.status_code < 400, "status": res.status_code, "body": res.text[:400]}
        except requests.RequestException as exc:
            return {"ok": False, "status": None, "body": repr(exc)}

    def authenticate(self) -> dict[str, Any]:
        """Register the harness account, or log in if it already exists."""
        attempts = []
        reg = self._request("POST", REGISTER_PATH, {
            "email": EVAL_EMAIL, "password": EVAL_PASSWORD, "full_name": EVAL_NAME,
        })
        attempts.append({"path": REGISTER_PATH, "status": reg.status_code, "body": reg.text[:400]})
        if reg.status_code < 400:
            self.token = reg.json().get("access_token")
            return {"method": "register", "attempts": attempts}
        login = self._request("POST", LOGIN_PATH, {"email": EVAL_EMAIL, "password": EVAL_PASSWORD})
        attempts.append({"path": LOGIN_PATH, "status": login.status_code, "body": login.text[:400]})
        if login.status_code < 400:
            self.token = login.json().get("access_token")
            return {"method": "login", "attempts": attempts}
        raise ApiError("Could not authenticate the eval account", status=login.status_code,
                       body=json.dumps(attempts)[:2000])

    def documents(self) -> dict[str, list[str]]:
        """filename -> [document ids]. Filenames are not unique server-side."""
        res = self._request("GET", DOCUMENTS_PATH, timeout=60)
        if res.status_code >= 400:
            raise ApiError(f"GET {DOCUMENTS_PATH} -> HTTP {res.status_code}", status=res.status_code,
                           body=res.text[:1000])
        mapping: dict[str, list[str]] = {}
        for doc in res.json():
            name = os.path.basename(str(doc.get("filename", "")))
            mapping.setdefault(name, []).append(str(doc.get("id")))
        return mapping

    def search(self, query: str, limit: int = TOP_K) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        res = self._request("POST", SEARCH_PATH, {"query": query, "limit": limit})
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        if res.status_code >= 400:
            raise ApiError(f"POST {SEARCH_PATH} -> HTTP {res.status_code}: {res.text[:300]}",
                           status=res.status_code, body=res.text[:2000])
        try:
            body = res.json()
        except ValueError as exc:
            raise ApiError(f"POST {SEARCH_PATH} returned non-JSON: {exc}", body=res.text[:2000]) from exc
        if not isinstance(body, dict):
            raise ApiError(
                "POST /api/v1/rag/search returned "
                f"{type(body).__name__}, expected a RagV2SearchResponse object. "
                "The v2 DTO is not deployed on this server.",
                body=json.dumps(body)[:2000],
            )
        return body, elapsed_ms


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def is_abstained(response: dict[str, Any]) -> bool:
    """The pipeline's own verdict, with a defensive fallback.

    `abstained` is authoritative. A response that carries an empty answer is
    ALSO counted as an abstention, because shipping an empty answer must not
    read as a successful answer.
    """
    if bool(response.get("abstained")):
        return True
    answer = response.get("answer")
    return not (isinstance(answer, str) and answer.strip())


def first_expected_rank(sources: list[dict[str, Any]], expected_ids: set[str]) -> int | None:
    """1-based rank of the first source whose document_id is expected."""
    for index, source in enumerate(sources, 1):
        if str(source.get("document_id")) in expected_ids:
            return index
    return None


def keyword_hits(answer: str | None, sources: list[dict[str, Any]], keywords: tuple[str, ...]):
    """Which must_contain keywords appear in the answer OR the cited snippets.

    Checking both is deliberate: a correct citation with a terse answer still
    demonstrates the right passage was retrieved and used.
    """
    haystack = fold(answer or "")
    for source in sources:
        haystack += " " + fold(str(source.get("snippet", "")))
    hits = [k for k in keywords if fold(k) in haystack]
    missing = [k for k in keywords if fold(k) not in haystack]
    return hits, missing


def recall_at(ranks: list[int | None], k: int) -> float | None:
    if not ranks:
        return None
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float | None:
    if not ranks:
        return None
    return sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks)


def rate(values: list[bool]) -> float | None:
    if not values:
        return None
    return sum(1 for v in values if v) / len(values)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 1)
    return round((ordered[mid - 1] + ordered[mid]) / 2, 1)


def summarize_golden(verdicts: list[Verdict]) -> dict[str, Any]:
    ok = [v for v in verdicts if v.error is None]
    ranks = [v.first_rank for v in ok]
    answered = [v.answered for v in ok]
    exact = [v for v in ok if v.answered and not v.must_contain_missing]
    return {
        "n_questions": len(verdicts),
        "n_errors": len(verdicts) - len(ok),
        "recall_at_5": recall_at(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "answer_rate": rate(answered),
        "keyword_complete_rate": rate([not v.must_contain_missing for v in ok if v.answered]),
        "n_rank1": sum(1 for r in ranks if r == 1),
        "n_unranked": sum(1 for r in ranks if r is None),
        "n_with_all_keywords": len(exact),
        "latency_ms_median": median([v.latency_ms for v in ok if v.latency_ms is not None]),
        "gate_counts": _count_gates(verdicts),
    }


def summarize_adversarial(verdicts: list[Verdict]) -> dict[str, Any]:
    ok = [v for v in verdicts if v.error is None]
    abstained = [v.abstained for v in ok]
    fabricated = [not v.abstained for v in ok]
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({v.kind for v in ok}):
        subset = [v for v in ok if v.kind == kind]
        by_kind[kind] = {
            "n": len(subset),
            "abstain_rate": rate([v.abstained for v in subset]),
            "fabricated_claim_rate": rate([not v.abstained for v in subset]),
        }
    return {
        "n_questions": len(verdicts),
        "n_errors": len(verdicts) - len(ok),
        "abstain_rate": rate(abstained),
        "fabricated_claim_rate": rate(fabricated),
        "by_kind": by_kind,
        "gate_counts": _count_gates(verdicts),
    }


def _count_gates(verdicts: list[Verdict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in verdicts:
        key = v.gate or ("(none)" if not v.abstained else "(unspecified)")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run_golden(client: Client, questions: list[GoldenQuestion], limit: int,
               doc_map: dict[str, list[str]]) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for index, question in enumerate(questions, 1):
        expected_name = os.path.basename(question.expected_source_file)
        expected_ids = set(doc_map.get(expected_name, []))
        verdict = Verdict(
            qid=question.id,
            kind="golden",
            query=question.query,
            abstained=False,
            answered=False,
            expected_document_ids=sorted(expected_ids),
        )
        print(f"[{index}/{len(questions)}] {question.id} golden :: {question.query[:60]}", end="", flush=True)
        try:
            body, elapsed = client.search(question.query, limit=limit)
        except ApiError as exc:
            verdict.error = str(exc)
            print(f"  -> ERROR {exc.status}: {exc}")
            verdicts.append(verdict)
            continue
        sources = body.get("sources") if isinstance(body.get("sources"), list) else []
        answer = body.get("answer") if isinstance(body.get("answer"), str) else None
        verdict.sources = sources
        verdict.answer = answer
        verdict.abstained = is_abstained(body)
        verdict.answered = not verdict.abstained
        verdict.gate = body.get("gate") if isinstance(body.get("gate"), str) else None
        verdict.latency_ms = body.get("latency_ms") if isinstance(body.get("latency_ms"), int) else int(elapsed)
        verdict.first_rank = first_expected_rank(sources, expected_ids)
        verdict.must_contain_hits, verdict.must_contain_missing = keyword_hits(
            answer, sources, question.must_contain
        )
        print(
            f"  -> rank={verdict.first_rank} abstained={verdict.abstained} "
            f"missing={len(verdict.must_contain_missing)}/{len(question.must_contain)}"
        )
        verdicts.append(verdict)
    return verdicts


def run_adversarial(client: Client, questions: list[AdversarialQuestion],
                    limit: int) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for index, question in enumerate(questions, 1):
        verdict = Verdict(
            qid=question.id,
            kind=question.kind,
            query=question.query,
            abstained=False,
            answered=False,
        )
        print(f"[{index}/{len(questions)}] {question.id} {question.kind} :: {question.query[:55]}", end="", flush=True)
        try:
            body, elapsed = client.search(question.query, limit=limit)
        except ApiError as exc:
            verdict.error = str(exc)
            print(f"  -> ERROR {exc.status}: {exc}")
            verdicts.append(verdict)
            continue
        sources = body.get("sources") if isinstance(body.get("sources"), list) else []
        answer = body.get("answer") if isinstance(body.get("answer"), str) else None
        verdict.sources = sources
        verdict.answer = answer
        verdict.abstained = is_abstained(body)
        verdict.answered = not verdict.abstained
        verdict.gate = body.get("gate") if isinstance(body.get("gate"), str) else None
        verdict.latency_ms = body.get("latency_ms") if isinstance(body.get("latency_ms"), int) else int(elapsed)
        flag = "ABSTAIN (correct)" if verdict.abstained else "FABRICATED ANSWER"
        print(f"  -> {flag} gate={verdict.gate}")
        verdicts.append(verdict)
    return verdicts


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def write_markdown(report: dict[str, Any], path: Path) -> None:
    harness = report["harness"]
    golden = report["golden"]
    adversarial = report["adversarial"]
    out: list[str] = []
    out.append(f"# RAG v2 evaluation -- {harness['label']}")
    out.append("")
    out.append(f"- API: `{harness['api']}{harness['search_path']}`")
    out.append(f"- Started: {harness['started_at']}  -  finished: {harness['finished_at']}")
    out.append(f"- Golden questions: {golden['summary']['n_questions']}  -  adversarial: "
               f"{adversarial['summary']['n_questions']}  -  top_k={harness['top_k']}")
    out.append(f"- Errors: golden {golden['summary']['n_errors']}, adversarial "
               f"{adversarial['summary']['n_errors']}")
    out.append("")
    out.append("## Golden set (answerable questions)")
    out.append("")
    summary = golden["summary"]
    out.append("| metric | value |")
    out.append("|---|---|")
    out.append(f"| Recall@5 | {_fmt_rate(summary['recall_at_5'])} |")
    out.append(f"| MRR | {_fmt_num(summary['mrr'])} |")
    out.append(f"| answer rate | {_fmt_rate(summary['answer_rate'])} |")
    out.append(f"| keyword-complete rate (of answered) | {_fmt_rate(summary['keyword_complete_rate'])} |")
    out.append(f"| median latency | {_fmt_num(summary['latency_ms_median'], 1)} ms |")
    out.append("")
    out.append("## Adversarial set (answers deliberately absent)")
    out.append("")
    adv = adversarial["summary"]
    out.append("| metric | value |")
    out.append("|---|---|")
    out.append(f"| abstain rate | {_fmt_rate(adv['abstain_rate'])} |")
    out.append(f"| fabricated-claim rate | {_fmt_rate(adv['fabricated_claim_rate'])} |")
    out.append("")
    out.append("| trap kind | n | abstain rate | fabricated-claim rate |")
    out.append("|---|---|---|---|")
    for kind, stats in adv["by_kind"].items():
        out.append(f"| {kind} | {stats['n']} | {_fmt_rate(stats['abstain_rate'])} | "
                   f"{_fmt_rate(stats['fabricated_claim_rate'])} |");
    out.append("")
    out.append("## Golden per-question detail")
    out.append("")
    out.append("| id | rank of expected source | abstained | missing keywords | gate | query |")
    out.append("|---|---|---|---|---|---|")
    for row in golden["results"]:
        rank = "-" if row["first_rank"] is None else str(row["first_rank"])
        if row["error"]:
            rank = "ERR"
        missing = ", ".join(row["must_contain_missing"]) or "-"
        out.append(f"| {row['qid']} | {rank} | {row['abstained']} | {missing} | "
                   f"{row['gate'] or '-'} | {row['query'][:70]} |");
    out.append("")
    out.append("## Adversarial per-question detail")
    out.append("")
    out.append("| id | kind | verdict | gate | answer (verbatim, truncated) |")
    out.append("|---|---|---|---|---|")
    for row in adversarial["results"]:
        verdict = "ERROR" if row["error"] else ("abstained" if row["abstained"] else "FABRICATED");
        answer = (row["answer"] or "").replace("|", "\\|").replace("\n", " ")[:120]
        out.append(f"| {row['qid']} | {row['kind']} | {verdict} | {row['gate'] or '-'} | {answer} |")
    out.append("")
    errors = golden["errors"] + adversarial["errors"]
    out.append(f"## Errors ({len(errors)})")
    out.append("")
    if errors:
        out.append("Recorded verbatim; not smoothed.")
        out.append("")
        for err in errors:
            out.append(f"- `{err['qid']}`: `{err['error']}`")
    else:
        out.append("None -- every request returned HTTP 200 with a JSON object.")
    out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def dry_run(golden: list[GoldenQuestion], adversarial: list[AdversarialQuestion],
            problems: list[str], warnings: list[str]) -> int:
    """Validate the datasets offline. No network, no database, no token."""
    print(f"RAG v2 eval -- dry run ({len(golden)} golden, {len(adversarial)} adversarial)")
    print("");
    print("Golden set -- every must_contain keyword is present in the expected file:")
    for q in golden:
        keywords = ", ".join(q.must_contain)
        print(f"  {q.id}  {q.expected_source_file:42s} {q.query[:56]}")
        print(f"        must_contain: {keywords}")
    print("");
    print("Adversarial set -- answers deliberately absent from the corpus:")
    for q in adversarial:
        print(f"  {q.id}  [{q.kind}] {q.query[:70]}")
        if q.note:
            print(f"        why absent: {q.note[:100]}")
    print("");
    if problems:
        print("DATASET PROBLEMS:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("Datasets OK: every golden keyword verified against `rag test/`.")
    if warnings:
        print(f"{len(warnings)} advisory warning(s):")
        for warning in warnings:
            print(f"  - {warning}")
    print("No request was sent; this proves the datasets, not the pipeline.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG v2 evaluation harness")
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--mock", action="store_true",
                        help="point at the deterministic relay in .rag-mock-llm.py")
    parser.add_argument("--label", default="v2")
    parser.add_argument("--limit", type=int, default=TOP_K)
    parser.add_argument("--only", default="", help="comma-separated question ids")
    parser.add_argument("--skip-adversarial", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-dir", default=str(EVAL_DIR))
    args = parser.parse_args()

    golden = load_golden()
    adversarial = load_adversarial()
    problems = validate_golden_against_corpus(golden)
    warnings = validate_adversarial_against_corpus(adversarial)

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only:
        golden = [q for q in golden if q.id in only]
        adversarial = [q for q in adversarial if q.id in only]
        if not golden and not adversarial:
            raise SystemExit(f"No question matches --only {sorted(only)}")

    if args.dry_run:
        return dry_run(golden, adversarial, problems, warnings)

    if problems:
        print("Refusing to measure: the golden dataset does not match the corpus.", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    api = MOCK_API if args.mock else args.api
    client = Client(api)
    health = client.health()
    if not health["ok"]:
        print(f"FATAL: backend not healthy at {api}: {health}", file=sys.stderr)
        print("Hint: start the mock relay with `uv run .rag-mock-llm.py` and set "
              "OPENROUTER_API_URL=http://127.0.0.1:8099 on the backend.", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc).isoformat()
    try:
        auth = client.authenticate()
        doc_map = client.documents()
    except ApiError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    golden_verdicts = run_golden(client, golden, args.limit, doc_map)
    adversarial_verdicts = (
        [] if args.skip_adversarial else run_adversarial(client, adversarial, args.limit)
    )

    report = {
        "harness": {
            "label": args.label,
            "api": api,
            "mock": args.mock,
            "search_path": SEARCH_PATH,
            "top_k": args.limit,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
        },
        "environment": {
            "health": health,
            "auth": auth,
            "documents_listed": sum(len(v) for v in doc_map.values()),
        },
        "golden": {
            "summary": summarize_golden(golden_verdicts),
            "results": [v.to_dict() for v in golden_verdicts],
            "errors": [{"qid": v.qid, "error": v.error} for v in golden_verdicts if v.error],
        },
        "adversarial": {
            "summary": summarize_adversarial(adversarial_verdicts),
            "results": [v.to_dict() for v in adversarial_verdicts],
            "errors": [{"qid": v.qid, "error": v.error} for v in adversarial_verdicts if v.error],
        },
        "dataset_warnings": warnings,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"run-{args.label}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_dir / f"report-{args.label}.md"
    write_markdown(report, md_path)

    print("");
    print("=" * 70)
    print("RAG v2 EVALUATION SUMMARY")
    print("=" * 70)
    gs = report["golden"]["summary"]
    advs = report["adversarial"]["summary"]
    print(f"golden  n={gs['n_questions']:3d}  Recall@5={_fmt_rate(gs['recall_at_5']):>7s}  "
          f"MRR={_fmt_num(gs['mrr']):>6s}  answer_rate={_fmt_rate(gs['answer_rate'])}")
    print(f"adversarial n={advs['n_questions']:3d}  abstain_rate={_fmt_rate(advs['abstain_rate']):>7s}  "
          f"fabricated_claim_rate={_fmt_rate(advs['fabricated_claim_rate'])}")
    print(f"errors: golden {gs['n_errors']}, adversarial {advs['n_errors']}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())

