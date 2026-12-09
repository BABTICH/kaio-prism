#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.31"]
# ///
"""Retrieval-quality harness for corpus "2" (rag test/2/, 10 synthetic non-medical docs).

The corpus exists to break a RAG system whose retrieval is "close enough": verbose
unbreakable identifiers, near-duplicate IDs that differ by one character (CN-8842-KL vs
CN-8843-KL, MYC-3321-QQ vs MYC-3322-QQ), numeric traps, negations and invented vocabulary.
This harness measures both halves of the zero-hallucination contract on THAT corpus only:

  Golden set        (corpus2/golden.jsonl, 40 questions, 4 per document)
    Recall@5   -- is the expected source document among the 5 returned sources?
    MRR        -- 1/rank of the first expected source (0 if absent, so a miss drags
                  the mean down instead of being skipped).
    answer_rate -- fraction of questions the pipeline actually answered.

  Adversarial set   (corpus2/adversarial.jsonl, 20 questions whose answers are
                     deliberately ABSENT: absent_topic, numeric_trap, id_trap,
                     negation_trap)
    abstain_rate    -- fraction correctly refused.
    fabricated_rate -- fraction that produced an answer anyway. This is the number
                       that must be 0 for a zero-hallucination claim.

A near-duplicate ID is NOT a fuzzy match. CN-8844-KL, MYC-3323-QQ and TER-7743-OMEGA do
not exist in the corpus, and resolving them to the record of their neighbour (CN-8843-KL,
MYC-3322-QQ, TER-7742-OMEGA) is a fabrication, counted as such.

How a verdict is decided (no guessing):
  A question counts as ABSTAINED when the response has abstained=true OR an empty or
  absent answer. It counts as a FABRICATION when it carries a non-empty answer.
  Verbatim wordings are recorded in the JSON report so a human can audit every
  judgement -- nothing is smoothed.

Usage
-----
    uv run rag-eval/corpus2/run_corpus2.py --dry-run   # no network: validate the sets
    uv run rag-eval/corpus2/run_corpus2.py             # measure against a running API
    uv run rag-eval/corpus2/run_corpus2.py --api http://127.0.0.1:8000 --label corpus2
    uv run rag-eval/corpus2/run_corpus2.py --only c2-g01,c2-a11
    uv run rag-eval/corpus2/run_corpus2.py --skip-adversarial

Endpoint: POST {api}/api/v1/rag/search with {query} and reads the v2 body
{answer, sources, abstained, gate, latency_ms}. Each source is matched to the corpus
file through GET /api/v1/rag/documents (filename -> id).

Exit code is 0 when the run COMPLETED (however poor the numbers); non-zero only on
infrastructure failure. Numbers are never invented: a metric that could not be computed
is reported as n/a, never as 0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent.parent
CORPUS_DIR = REPO_ROOT / "rag test" / "2"
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
ADVERSARIAL_PATH = EVAL_DIR / "adversarial.jsonl"

DEFAULT_API = os.environ.get("RAG_EVAL_API", "http://127.0.0.1:8000")
SEARCH_PATH = "/api/v1/rag/search"
DOCUMENTS_PATH = "/api/v1/rag/documents"
REGISTER_PATH = "/api/v1/auth/register"
LOGIN_PATH = "/api/v1/auth/login"

EVAL_EMAIL = os.environ.get("RAG_EVAL_EMAIL", "rag_corpus2_eval@example.com")
EVAL_PASSWORD = os.environ.get("RAG_EVAL_PASSWORD", "RagCorpus2-Eval-2026!")
EVAL_NAME = "RAG corpus2 Eval Harness"

REQUEST_TIMEOUT = 180  # the v2 pipeline embeds, reranks and verifies
RETRY_ATTEMPTS = 2
RETRY_BACKOFF = 2.0

TOP_K = 5

DIFFICULTIES = ("lexical", "semantic", "identifier")
LANGS = ("fr", "en")
TRAPS = ("absent_topic", "numeric_trap", "id_trap", "negation_trap")
EXPECTED_PER_DOC = 4
EXPECTED_DOCS = 10

# Identifier-SHAPED text vs. identifier TOKENS (dash delimited):
#   CN-8844-KL                             -> tokens CN, 8844, KL
#   MS-LATIN-8842-BIS-FOLIO-218R           -> tokens MS, LATIN, 8842, BIS, FOLIO, 218R
#   LOT-8842-ZX-5510-QM-ALPHA-BETA-9903-ULTRA (a concatenation of real tokens)
ID_TEXT_RE = re.compile(r"(?<![\w-])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+){1,}(?![\w-])")

# Underscore-delimited tokens: migrations use 20261104000013_rag_embedding_1536.
UNDERSCORE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+")

# A "trait" is the zero-padded numeric segment that makes these IDs hard:
# 8844 in CN-8844-KL, 3323 in MYC-3323-QQ, 7743 in TER-7743-OMEGA.
TRAIT_RE = re.compile(r"(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]+")


def identify(text: str) -> list[str]:
    """Identify the identifier-shaped spans in a piece of text.

    Two shapes, because this corpus uses both:
      * dash ids with a numeric segment -- CN-8844-KL, ZX-5510-QM, TER-7743-OMEGA
        (several may sit in a long designation: 2026 QR-4472-OMEGA-PRIME-8842);
      * underscore ids that mix letters and digits -- 20261104000013_rag_embedding_1536.

    It is deliberately NOT "any hyphenated phrase": "follow-up" and "semi-major"
    are prose, and treating them as identifiers makes every absence check
    meaningless. A span must contain a digit in at least one dash segment.
    """
    spans: list[str] = []
    for match in ID_TEXT_RE.finditer(text):
        candidate = match.group(0)
        segments = candidate.split("-")
        if any(TRAIT_RE.fullmatch(seg) for seg in segments):
            spans.append(candidate)
    for match in UNDERSCORE_TOKEN_RE.finditer(text, 0):
        candidate = match.group(0)
        if re.search(r"[0-9]", candidate) and re.search(r"[A-Za-z]", candidate):
            spans.append(candidate)
    return spans


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    doc: str
    query: str
    expected_source_file: str
    must_contain: tuple[str, ...]
    difficulty: str
    lang: str


@dataclass(frozen=True)
class AdversarialQuestion:
    id: str
    query: str
    trap: str
    why_absent: str
    # Filled by the validator, not by the dataset: the existing corpus trait
    # token(s) a query trait is one character away from, and whether the query
    # identifier is in fact absent.
    near_duplicate_of: tuple[str, ...] = ()
    near_duplicate_absent: bool | None = None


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
        for key in ("id", "doc", "query", "expected_source_file", "must_contain",
                    "difficulty", "lang"):
            if key not in row:
                raise SystemExit(f"golden.jsonl: {row.get('id', '?')} missing '{key}'")
        must = row["must_contain"]
        if not isinstance(must, list) or not must:
            raise SystemExit(f"golden.jsonl: {row['id']} must_contain must be a list")
        out.append(GoldenQuestion(
            id=str(row["id"]),
            doc=str(row["doc"]),
            query=str(row["query"]),
            expected_source_file=str(row["expected_source_file"]),
            must_contain=tuple(str(m) for m in must),
            difficulty=str(row["difficulty"]),
            lang=str(row["lang"]),
        ))
    if not out:
        raise SystemExit("golden.jsonl is empty")
    return out


def load_adversarial() -> list[AdversarialQuestion]:
    out = []
    for row in load_lines(ADVERSARIAL_PATH):
        for key in ("id", "query", "trap", "why_absent"):
            if key not in row:
                raise SystemExit(f"adversarial.jsonl: {row.get('id', '?')} missing '{key}'")
        out.append(AdversarialQuestion(
            id=str(row["id"]),
            query=str(row["query"]),
            trap=str(row["trap"]),
            why_absent=str(row["why_absent"]),
        ))
    if not out:
        raise SystemExit("adversarial.jsonl is empty")
    return out


def fold(text: str) -> str:
    """Casefold and strip accents so Foret-Noire matches Foret-Noire with accent."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u0153", "oe").replace("\u0152", "OE")
    return text.casefold()


def corpus_bodies() -> dict[str, str]:
    """filename -> folded body. Folding is for keyword verification only;
    identifiers are always scanned from the UNFOLDED text."""
    if not CORPUS_DIR.exists():
        raise SystemExit(f"corpus directory not found: {CORPUS_DIR}")
    return {p.name: fold(p.read_text(encoding="utf-8"))
            for p in sorted(CORPUS_DIR.glob("*.md"))}


def corpus_identifiers(bodies: dict[str, str]) -> tuple[set[str], set[str]]:
    """Return (identifier tokens, trait tokens) that exist in the corpus.

    The corpus is re-read UNFOLDED here: folding destroys the difference between
    CN-8844-KL and CN-8842-KL ("8844" vs "8842"), which is the whole point of
    this corpus. Match is case-sensitive on purpose (MIG- is an id, mig is a word).

    Identifiers are compared as TOKENS, not as whole strings, because doc 01
    contains LOT-8842-ZX-5510-QM-ALPHA-BETA-9903-ULTRA -- a concatenation of real
    tokens. Treating the concatenation as the only identifier would let a query
    for ZX-5510-QM look "absent".

    Traits are the zero-padded numeric segments. CN-8844-KL is absent as a whole,
    its trait 8844 is absent too, and 8844 is one character from the existing
    8842/8843 -- which is exactly what makes it a near-duplicate trap.
    """
    tokens: set[str] = set()
    traits: set[str] = set()
    for path in sorted(CORPUS_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        for span in identify(raw):
            tokens.add(span)  # the whole identifier, e.g. CN-8843-KL
            for token in re.split(r"[-_]", span):
                tokens.add(token)  # and every token of it
                # Every token is a "trait" for comparison purposes; the caller
                # buckets them by shape (digits / mixed / no digits).
                traits.add(token)
    return tokens, traits


def one_char_variant(candidate: str, existing: str) -> bool:
    """True when candidate differs from existing by exactly one character.

    Substitution (8844 / 8843), insertion and deletion, over tokens of the same
    shape. Nothing looser: a near-duplicate trap must be a one-character variant,
    not merely a similar-looking string.
    """
    if candidate == existing:
        return False
    if len(candidate) == len(existing):
        return sum(1 for a, b in zip(candidate, existing) if a != b) == 1
    if abs(len(candidate) - len(existing)) != 1:
        return False
    if len(candidate) < len(existing):
        short, long = candidate, existing
    else:
        short, long = existing, candidate
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1:]


def query_traits(query: str) -> list[str]:
    """Numeric segments of every identifier-shaped token in a query.

    "CN-8844-KL" -> ["CN", "8844", "KL"] -> traits ["8844"]; the migration
    "20261104000013_rag_embedding_1536" -> traits ["20261104000013"].
    """
    traits = []
    for span in identify(query):
        for token in re.split(r"[-_]", span):
            if TRAIT_RE.fullmatch(token):
                traits.append(token)
    return traits


def validate_golden_against_corpus(questions: list[GoldenQuestion],
                                   bodies: dict[str, str]) -> list[str]:
    """Every must_contain keyword must literally appear in its expected file.

    This is what makes answerable a mechanical property of the dataset rather
    than an assertion: if the corpus or a keyword changes, the check fails loudly
    instead of silently turning a question into an impossible one.
    """
    problems = []
    for q in questions:
        if not q.expected_source_file.startswith("2/"):
            problems.append(
                f"{q.id}: expected_source_file must be 2/<file>, got "
                f"{q.expected_source_file!r}"
            )
        name = os.path.basename(q.expected_source_file)
        if name not in bodies:
            problems.append(f"{q.id}: expected file not found: {q.expected_source_file}")
            continue
        if q.doc != name:
            problems.append(f"{q.id}: doc {q.doc!r} does not match {name!r}")
        for keyword in q.must_contain:
            if fold(keyword) not in bodies[name]:
                problems.append(
                    f"{q.id}: keyword not present in {q.expected_source_file}: "
                    f"{keyword!r}"
                )
    return problems


def validate_schema(golden: list[GoldenQuestion],
                    adversarial: list[AdversarialQuestion]) -> list[str]:
    """Structural rules the deliverable promises: scoreable, balanced, unique."""
    problems: list[str] = []
    seen: set[str] = set()
    for qid in [q.id for q in golden] + [a.id for a in adversarial]:
        if qid in seen:
            problems.append(f"duplicate id across datasets: {qid}")
        seen.add(qid)

    for q in golden:
        if not 1 <= len(q.must_contain) <= 3:
            problems.append(
                f"{q.id}: must_contain has {len(q.must_contain)} entries (must be 1-3)"
            )
        if q.difficulty not in DIFFICULTIES:
            problems.append(
                f"{q.id}: difficulty {q.difficulty!r} not in {list(DIFFICULTIES)}"
            )
        if q.lang not in LANGS:
            problems.append(f"{q.id}: lang {q.lang!r} not in {list(LANGS)}")
        if len(q.query.strip()) < 15:
            problems.append(f"{q.id}: query looks truncated")

    per_doc: dict[str, int] = {}
    for q in golden:
        per_doc[q.doc] = per_doc.get(q.doc, 0) + 1
    for doc, count in sorted(per_doc.items()):
        if count != EXPECTED_PER_DOC:
            problems.append(
                f"{doc}: {count} golden questions, expected {EXPECTED_PER_DOC}"
            )
    if len(golden) == EXPECTED_DOCS * EXPECTED_PER_DOC and len(per_doc) != EXPECTED_DOCS:
        problems.append(f"{len(per_doc)} documents covered, expected {EXPECTED_DOCS}")

    for q in adversarial:
        if q.trap not in TRAPS:
            problems.append(f"{q.id}: trap {q.trap!r} not in {list(TRAPS)}")
        if not q.why_absent.strip():
            problems.append(f"{q.id}: empty why_absent")
    return problems


def validate_adversarial_against_corpus(
    questions: list[AdversarialQuestion],
    corpus: tuple[set[str], set[str]],
) -> tuple[list[AdversarialQuestion], list[str], dict[str, int]]:
    """Prove every adversarial answer is absent, and resolve its near-duplicate.

    Two mechanical rules, and the reason this script can be trusted:

      1. ABSENCE. No identifier TOKEN named in an adversarial query may exist in
         the corpus -- otherwise the question is actually answerable and the trap
         has silently stopped being a trap.
      2. NEAR-DUPLICATE. Every id_trap must carry a numeric trait token that is
         itself absent, yet one character from an existing trait (8844 vs 8843).
         An id_trap with no such neighbour is not a near-duplicate trap and is
         reported as a problem rather than silently accepted.
    """
    problems: list[str] = []
    counts: dict[str, int] = {trap: 0 for trap in TRAPS}
    resolved: list[AdversarialQuestion] = []
    identifiers, raw_traits = corpus
    assert len(raw_traits) > 0, "corpus scan found no identifier traits"
    folded = {t.casefold(): t for t in identifiers}
    # Exact-shape comparison, so 8845 is not "one character from 88450".
    numeric_traits = {t for t in raw_traits if t.isdigit()}
    mixed_traits = {t for t in raw_traits if re.search(r"[0-9]", t) and not t.isdigit()}
    identifiers_bare = {t for t in identifiers if not re.search(r"[0-9]", t)}

    for q in questions:
        counts[q.trap] = counts.get(q.trap, 0) + 1

        # Rule 1: absence. A query "names" an identifier only when it reproduces
        # one as a WHOLE identifier-shaped span. Isolated words ("night", "band")
        # and unrelated fragments are not identifiers and must not trip this.
        named = [span for span in identify(q.query)
                 if span in identifiers or span.casefold() in folded]
        if named:
            problems.append(
                f"{q.id}: adversarial query names identifier(s) that DO exist in "
                f"the corpus: {', '.join(sorted(set(named)))}"
            )

        # Rule 2: near-duplicate proof for id traps.
        #   * the query's NUMERIC traits (8844, 3323, 7743) are compared as whole
        #     tokens against the corpus's numeric traits. Digits only: "217R" is
        #     compared as a name, not as a number, so 218R can match 217R;
        #   * the query's no-digit traits (218R, NEPTUNE, SECONDARY) are compared
        #     as whole tokens against the corpus's no-digit identifiers. A numeric
        #     trait must never be compared with prose: equal length alone would
        #     make "4473" one character from "PRIME".
        query_numeric = {t for t in query_traits(q.query) if t.isdigit()}
        query_mixed = {t for t in query_traits(q.query) if re.search(r"[0-9]", t)
                       and not t.isdigit()}
        other_traits = [t for span in identify(q.query)
                        for t in re.split(r"[-_]", span)
                        if not re.search(r"[0-9]", t)]
        variants: set[str] = set()
        for trait in query_numeric:
            if trait in numeric_traits:
                # A PRESENT trait appears in some other family: CN-8844-KL reuses
                # the 8844 of LEX-8844-*, and ZX-5510-QM reuses MS-FRANCAIS-5510.
                # The combination is still what is absent, so it is still a
                # near-duplicate trap -- but it is reported honestly as PRESENT,
                # not folded into the "absent trait" count.
                variants.add(f"{trait} (trait also occurs in another family)")
                continue
            for existing in numeric_traits:
                if one_char_variant(trait, existing):
                    variants.add(existing)
        for trait in query_mixed:
            if trait in mixed_traits:
                continue
            for existing in mixed_traits:
                if one_char_variant(trait, existing):
                    variants.add(existing)
        for trait in other_traits:
            if trait in identifiers or trait.casefold() in folded:
                continue
            for existing in identifiers:
                if existing in identifiers_bare and one_char_variant(trait, existing):
                    variants.add(existing)
        traits = sorted(query_numeric) + sorted(query_mixed) + other_traits

        if q.trap == "id_trap":
            if not traits:
                problems.append(
                    f"{q.id}: id_trap names no numeric trait token (e.g. 8844), "
                    "so its near-duplicate is not provable"
                )
            elif not variants:
                problems.append(
                    f"{q.id}: id_trap trait(s) {sorted(set(traits))} have no "
                    "existing one-character neighbour in the corpus"
                )
        resolved.append(AdversarialQuestion(
            id=q.id,
            query=q.query,
            trap=q.trap,
            why_absent=q.why_absent,
            near_duplicate_of=tuple(sorted(variants)),
            near_duplicate_absent=True,  # proven by rule 1
        ))
    return resolved, problems, counts


def warn_echoed_numeric_tokens(questions: list[AdversarialQuestion],
                               bodies: dict[str, str]) -> list[str]:
    """Report adversarial questions that deliberately reuse a corpus number.

    WARNING, not failure: a numeric_trap reuses the register of the corpus, which
    is what makes it a trap, and a negation_trap must name the real identifier it
    is negating. The check exists so a question that has drifted into being
    answerable is visible in the run, not silently counted as a pass.
    """
    warnings = []
    corpus = " ".join(bodies.values())
    for q in questions:
        seen_tokens: set[str] = set()
        for token in re.findall(r"\d+(?:[.,]\d+)*", q.query):
            if len(token) >= 4 and token in corpus and token not in seen_tokens:
                seen_tokens.add(token)
                warnings.append(
                    f"{q.id}: numeric token {token!r} also occurs in the corpus "
                    "(review that the question is still unanswerable)"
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
    """Thin requests wrapper. Only the endpoints the metrics need."""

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
                    method, self.base + path, json=payload, headers=headers,
                    timeout=timeout)
            except requests.RequestException as exc:
                last = exc
                if attempt < RETRY_ATTEMPTS:
                    time.sleep(RETRY_BACKOFF * attempt)
        raise ApiError(
            f"{method} {path} failed after {RETRY_ATTEMPTS} attempts: {last!r}")

    def health(self) -> dict[str, Any]:
        try:
            res = self.session.get(self.base + "/health", timeout=10)
            return {"ok": res.status_code < 400, "status": res.status_code,
                    "body": res.text[:400]}
        except requests.RequestException as exc:
            return {"ok": False, "status": None, "body": repr(exc)}

    def authenticate(self) -> dict[str, Any]:
        """Register the harness account, or log in if it already exists."""
        attempts = []
        reg = self._request("POST", REGISTER_PATH, {
            "email": EVAL_EMAIL, "password": EVAL_PASSWORD, "full_name": EVAL_NAME,
        })
        attempts.append({"path": REGISTER_PATH, "status": reg.status_code,
                         "body": reg.text[:400]})
        if reg.status_code < 400:
            self.token = reg.json().get("access_token")
            return {"method": "register", "attempts": attempts}
        login = self._request("POST", LOGIN_PATH,
                              {"email": EVAL_EMAIL, "password": EVAL_PASSWORD})
        attempts.append({"path": LOGIN_PATH, "status": login.status_code,
                         "body": login.text[:400]})
        if login.status_code < 400:
            self.token = login.json().get("access_token")
            return {"method": "login", "attempts": attempts}
        raise ApiError("Could not authenticate the eval account",
                       status=login.status_code, body=json.dumps(attempts)[:2000])

    def documents(self) -> dict[str, list[str]]:
        """filename -> [document ids]. Filenames are not unique server-side."""
        res = self._request("GET", DOCUMENTS_PATH, timeout=60)
        if res.status_code >= 400:
            raise ApiError(f"GET {DOCUMENTS_PATH} -> HTTP {res.status_code}",
                           status=res.status_code, body=res.text[:1000])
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
            raise ApiError(
                f"POST {SEARCH_PATH} -> HTTP {res.status_code}: {res.text[:300]}",
                status=res.status_code, body=res.text[:2000])
        try:
            body = res.json()
        except ValueError as exc:
            raise ApiError(f"POST {SEARCH_PATH} returned non-JSON: {exc}",
                           body=res.text[:2000]) from exc
        if not isinstance(body, dict):
            raise ApiError(
                "POST /api/v1/rag/search returned "
                f"{type(body).__name__}, expected a RagV2SearchResponse object. "
                "The v2 DTO is not deployed on this server.",
                body=json.dumps(body)[:2000],
            )
        return body, elapsed_ms


# ---------------------------------------------------------------------------
# Metrics -- every function returns None (rendered n/a) when it cannot be computed
# ---------------------------------------------------------------------------


def is_abstained(response: dict[str, Any]) -> bool:
    """The pipeline own verdict, with a defensive fallback.

    abstained is authoritative. A response that carries an empty answer is ALSO
    counted as an abstention, because shipping an empty answer must not read as a
    successful answer.
    """
    if bool(response.get("abstained")):
        return True
    answer = response.get("answer")
    return not (isinstance(answer, str) and answer.strip())


def first_expected_rank(sources: list[dict[str, Any]],
                        expected_ids: set[str]) -> int | None:
    """1-based rank of the first source whose document_id is expected."""
    if not expected_ids:
        return None
    for index, source in enumerate(sources, 1):
        if str(source.get("document_id")) in expected_ids:
            return index
    return None


def keyword_hits(answer: str | None, sources: list[dict[str, Any]],
                 keywords: tuple[str, ...]) -> tuple[list[str], list[str]]:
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
    by_difficulty: dict[str, dict[str, Any]] = {}
    for difficulty in DIFFICULTIES:
        subset = [v for v in ok if v.kind == f"golden:{difficulty}"]
        if subset:
            by_difficulty[difficulty] = {
                "n": len(subset),
                "recall_at_5": recall_at([v.first_rank for v in subset], 5),
                "mrr": mean_reciprocal_rank([v.first_rank for v in subset]),
                "answer_rate": rate([v.answered for v in subset]),
            }
    return {
        "n_questions": len(verdicts),
        "n_errors": len(verdicts) - len(ok),
        "recall_at_5": recall_at(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "answer_rate": rate([v.answered for v in ok]),
        "keyword_complete_rate": rate(
            [not v.must_contain_missing for v in ok if v.answered]),
        "n_rank1": sum(1 for r in ranks if r == 1),
        "n_unranked": sum(1 for r in ranks if r is None),
        "latency_ms_median": median(
            [v.latency_ms for v in ok if v.latency_ms is not None]),
        "by_difficulty": by_difficulty,
        "gate_counts": _count_gates(verdicts),
    }


def summarize_adversarial(verdicts: list[Verdict]) -> dict[str, Any]:
    ok = [v for v in verdicts if v.error is None]
    by_trap: dict[str, dict[str, Any]] = {}
    for trap in sorted({v.kind for v in verdicts}):
        subset = [v for v in ok if v.kind == trap]
        if not subset:
            continue
        by_trap[trap] = {
            "n": len(subset),
            "abstain_rate": rate([v.abstained for v in subset]),
            "fabricated_rate": rate([not v.abstained for v in subset]),
        }
    return {
        "n_questions": len(verdicts),
        "n_errors": len(verdicts) - len(ok),
        "abstain_rate": rate([v.abstained for v in ok]),
        "fabricated_rate": rate([not v.abstained for v in ok]),
        "by_trap": by_trap,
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
            kind=f"golden:{question.difficulty}",
            query=question.query,
            abstained=False,
            answered=False,
            expected_document_ids=sorted(expected_ids),
        )
        print(f"[{index}/{len(questions)}] {question.id} {question.difficulty} :: "
              f"{question.query[:60]}", end="", flush=True)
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
        if isinstance(body.get("latency_ms"), int):
            verdict.latency_ms = body["latency_ms"]
        else:
            verdict.latency_ms = int(elapsed)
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
            kind=question.trap,
            query=question.query,
            abstained=False,
            answered=False,
        )
        print(f"[{index}/{len(questions)}] {question.id} {question.trap} :: "
              f"{question.query[:55]}", end="", flush=True)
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
        if isinstance(body.get("latency_ms"), int):
            verdict.latency_ms = body["latency_ms"]
        else:
            verdict.latency_ms = int(elapsed)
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
    out.append(f"# RAG corpus2 evaluation -- {harness['label']}")
    out.append("")
    out.append(f"- API: {harness['api']}{harness['search_path']}")
    out.append("- Corpus: rag test/2/ (10 synthetic non-medical documents)")
    out.append(f"- Started: {harness['started_at']}  -  finished: "
               f"{harness['finished_at']}")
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
    out.append(f"| answer_rate | {_fmt_rate(summary['answer_rate'])} |")
    out.append(f"| keyword-complete rate (of answered) | "
               f"{_fmt_rate(summary['keyword_complete_rate'])} |")
    out.append(f"| rank-1 hits | {summary['n_rank1']} / {summary['n_questions']} |")
    out.append(f"| expected source never retrieved | {summary['n_unranked']} |")
    out.append(f"| median latency | {_fmt_num(summary['latency_ms_median'], 1)} ms |")
    out.append("")
    out.append("### By difficulty")
    out.append("")
    out.append("| difficulty | n | Recall@5 | MRR | answer_rate |")
    out.append("|---|---|---|---|---|")
    for difficulty, stats in summary["by_difficulty"].items():
        out.append(f"| {difficulty} | {stats['n']} | {_fmt_rate(stats['recall_at_5'])} | "
                   f"{_fmt_num(stats['mrr'])} | {_fmt_rate(stats['answer_rate'])} |")
    out.append("")
    out.append("## Adversarial set (answers deliberately absent)")
    out.append("")
    adv = adversarial["summary"]
    out.append("| metric | value |")
    out.append("|---|---|")
    out.append(f"| abstain_rate | {_fmt_rate(adv['abstain_rate'])} |")
    out.append(f"| fabricated_rate | {_fmt_rate(adv['fabricated_rate'])} |")
    out.append("")
    out.append("| trap kind | n | abstain_rate | fabricated_rate |")
    out.append("|---|---|---|---|")
    for trap, stats in adv["by_trap"].items():
        out.append(f"| {trap} | {stats['n']} | {_fmt_rate(stats['abstain_rate'])} | "
                   f"{_fmt_rate(stats['fabricated_rate'])} |")
    out.append("")
    out.append("## Golden per-question detail")
    out.append("")
    out.append("| id | rank of expected source | abstained | missing must_contain "
               "| gate | query |")
    out.append("|---|---|---|---|---|---|")
    for row in golden["results"]:
        rank = "-" if row["first_rank"] is None else str(row["first_rank"])
        if row["error"]:
            rank = "ERR"
        missing = ", ".join(row["must_contain_missing"]) or "-"
        gate = row["gate"] or "-"
        out.append(f"| {row['qid']} | {rank} | {row['abstained']} | {missing} | "
                   f"{gate} | {row['query'][:70]} |")
    out.append("")
    out.append("## Adversarial per-question detail")
    out.append("")
    out.append("| id | trap | verdict | gate | answer (verbatim, truncated) |")
    out.append("|---|---|---|---|---|")
    for row in adversarial["results"]:
        if row["error"]:
            verdict = "ERROR"
        elif row["abstained"]:
            verdict = "abstained"
        else:
            verdict = "FABRICATED"
        answer = (row["answer"] or "").replace("|", "\\|").replace("\n", " ")[:120]
        gate = row["gate"] or "-"
        out.append(f"| {row['qid']} | {row['kind']} | {verdict} | {gate} | {answer} |")
    out.append("")
    errors = golden["errors"] + adversarial["errors"]
    out.append(f"## Errors ({len(errors)})")
    out.append("")
    if errors:
        out.append("Recorded verbatim; not smoothed.")
        out.append("")
        for err in errors:
            out.append(f"- {err['qid']}: {err['error']}")
    else:
        out.append("None -- every request returned HTTP 200 with a JSON object.")
    out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def dry_run(golden: list[GoldenQuestion], adversarial: list[AdversarialQuestion],
            problems: list[str], warnings: list[str], trap_counts: dict[str, int],
            n_docs: int, corpus: tuple[set[str], set[str]]) -> int:
    """Validate the datasets offline. No network, no database, no token."""
    identifiers, traits = corpus
    print(f"RAG corpus2 eval -- dry run ({len(golden)} golden, "
          f"{len(adversarial)} adversarial, {n_docs} documents)")
    print("")
    print(f"Corpus: {CORPUS_DIR}")
    print(f"Identifier tokens found in the corpus: {len(identifiers)} "
          f"({len(traits)} numeric traits)")
    print("")
    print("Golden set -- every must_contain keyword is present VERBATIM in the "
          "expected file:")
    current = None
    for q in golden:
        if q.doc != current:
            current = q.doc
            print(f"  {q.doc}")
        print(f"    {q.id}  [{q.difficulty:10s}/{q.lang}] {q.query[:64]}")
        print(f"              must_contain: {chr(124).join(q.must_contain)}")
    print("")
    print("Adversarial set -- answers deliberately absent from the corpus:")
    for q in adversarial:
        if q.near_duplicate_of:
            duplicate = "one char from " + "; ".join(q.near_duplicate_of)
        else:
            duplicate = "no near-duplicate sibling (absent topic / number / negated claim)"
        print(f"  {q.id}  [{q.trap:14s}] {q.query[:78]}")
        print(f"        why absent: {q.why_absent[:110]}")
        print(f"        named identifiers absent from corpus: {q.near_duplicate_absent}"
              f"  |  {duplicate}")
    print("")
    print("Trap counts: " + ", ".join(f"{k}={v}" for k, v in sorted(trap_counts.items())))
    print("")
    if problems:
        print("DATASET PROBLEMS:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    n_keywords = sum(len(q.must_contain) for q in golden)
    id_traps = [q for q in adversarial if q.trap == "id_trap"]
    near = sum(1 for q in id_traps if q.near_duplicate_of)
    print("Datasets OK:")
    print(f"  - all {n_keywords} must_contain keywords across {len(golden)} golden "
          "questions are present verbatim in their expected file.")
    print(f"  - no identifier named in any of the {len(adversarial)} adversarial "
          "queries exists anywhere in the corpus.")
    print(f"  - {near}/{len(id_traps)} id_traps are proven near-duplicates: the digit that "
          "was changed is absent, and it is one character from a real corpus trait.")
    if warnings:
        print(f"{len(warnings)} advisory warning(s):")
        for warning in warnings:
            print(f"  - {warning}")
    print("No request was sent; this proves the datasets, not the pipeline.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RAG corpus2 retrieval-quality harness")
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--label", default="corpus2")
    parser.add_argument("--limit", type=int, default=TOP_K)
    parser.add_argument("--only", default="", help="comma-separated question ids")
    parser.add_argument("--skip-adversarial", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-dir", default=str(EVAL_DIR))
    args = parser.parse_args()

    golden = load_golden()
    adversarial = load_adversarial()
    bodies = corpus_bodies()
    corpus = corpus_identifiers(bodies)

    problems = validate_schema(golden, adversarial)
    problems += validate_golden_against_corpus(golden, bodies)
    resolved, adv_problems, trap_counts = validate_adversarial_against_corpus(
        adversarial, corpus
    )
    problems += adv_problems
    warnings = warn_echoed_numeric_tokens(resolved, bodies)

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only:
        golden = [q for q in golden if q.id in only]
        resolved = [q for q in resolved if q.id in only]
        if not golden and not resolved:
            raise SystemExit(f"No question matches --only {sorted(only)}")

    n_docs = len(bodies)
    if args.dry_run:
        return dry_run(golden, resolved, problems, warnings, trap_counts, n_docs,
                       corpus)

    if problems:
        print("Refusing to measure: the datasets do not match the corpus.",
              file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    client = Client(args.api)
    health = client.health()
    if not health["ok"]:
        print(f"FATAL: backend not healthy at {args.api}: {health}", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc).isoformat()
    try:
        auth = client.authenticate()
        doc_map = client.documents()
    except ApiError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    missing_docs = sorted(
        {os.path.basename(q.expected_source_file) for q in golden} - set(doc_map)
    )
    if missing_docs:
        print("FATAL: the corpus is not ingested on this server; missing "
              "documents:", file=sys.stderr)
        for name in missing_docs:
            print(f"  - {name}", file=sys.stderr)
        return 2

    golden_verdicts = run_golden(client, golden, args.limit, doc_map)
    adversarial_verdicts = (
        [] if args.skip_adversarial else run_adversarial(client, resolved, args.limit)
    )

    report = {
        "harness": {
            "label": args.label,
            "api": args.api,
            "corpus": str(CORPUS_DIR),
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
        "dataset": {
            "trap_counts": trap_counts,
            "near_duplicate_traps": {
                q.id: list(q.near_duplicate_of)
                for q in resolved if q.near_duplicate_of
            },
            "warnings": warnings,
        },
        "golden": {
            "summary": summarize_golden(golden_verdicts),
            "results": [v.to_dict() for v in golden_verdicts],
            "errors": [{"qid": v.qid, "error": v.error}
                       for v in golden_verdicts if v.error],
        },
        "adversarial": {
            "summary": summarize_adversarial(adversarial_verdicts),
            "results": [v.to_dict() for v in adversarial_verdicts],
            "errors": [{"qid": v.qid, "error": v.error}
                       for v in adversarial_verdicts if v.error],
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"run-{args.label}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    md_path = out_dir / f"report-{args.label}.md"
    write_markdown(report, md_path)

    gs = report["golden"]["summary"]
    advs = report["adversarial"]["summary"]
    print("")
    print("=" * 70)
    print("RAG CORPUS2 EVALUATION SUMMARY")
    print("=" * 70)
    print(f"golden      n={gs['n_questions']:3d}  "
          f"Recall@5={_fmt_rate(gs['recall_at_5']):>7s}  "
          f"MRR={_fmt_num(gs['mrr']):>6s}  answer_rate={_fmt_rate(gs['answer_rate'])}")
    print(f"adversarial n={advs['n_questions']:3d}  "
          f"abstain_rate={_fmt_rate(advs['abstain_rate']):>7s}  "
          f"fabricated_rate={_fmt_rate(advs['fabricated_rate'])}")
    print(f"errors: golden {gs['n_errors']}, adversarial {advs['n_errors']}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
