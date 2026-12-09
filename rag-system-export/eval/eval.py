#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.31"]
# ///
"""
RAG retrieval quality harness for the Medosa (MedCore) Rust backend.

Measures Recall@1/@3/@5 and MRR of POST /api/v1/rag/search against a hand-built
question bank whose expected answers were read out of the corpus in
`rag test/` (1*.md medical French, 2*.md non-medical English).

The harness is deliberately *frozen*: the same script produces the baseline
and the post-fix measurement so the Lead can diff the numbers. Nothing here
depends on which defects are currently live.

Usage
-----
    uv run rag-eval/eval.py                     # measure, write baseline.json + report-baseline.md
    uv run rag-eval/eval.py --label post-fix    # same, writes post-fix.json + report-post-fix.md
    uv run rag-eval/eval.py --compare baseline.json   # print side-by-side diff vs a saved run
    uv run rag-eval/eval.py --dry-run           # no network: print the bank and exit
    uv run rag-eval/eval.py --only 1,4,12       # run a subset of bank ids
    uv run rag-eval/eval.py --reps 3            # repeat each query N times to measure stability

Exit code is 0 when the run completed (even if quality is poor); non-zero only
on infrastructure failure (API down, auth impossible). Errors are recorded
verbatim in the report -- never smoothed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "rag-eval"
CORPUS_DIR = REPO_ROOT / "rag test"

API_BASE = os.environ.get("RAG_EVAL_API", "http://127.0.0.1:8000")
SEARCH_PATH = "/api/v1/rag/search"
REGISTER_PATH = "/api/v1/auth/register"
LOGIN_PATH = "/api/v1/auth/login"

# A throwaway account; the harness registers it once and logs in thereafter.
EVAL_EMAIL = os.environ.get("RAG_EVAL_EMAIL", "rag_eval_harness@example.com")
EVAL_PASSWORD = os.environ.get("RAG_EVAL_PASSWORD", "RagEval-Harness-2026!")
EVAL_NAME = "RAG Eval Harness"

REQUEST_TIMEOUT = 120  # embeddings call OpenRouter; be generous
RETRY_ATTEMPTS = 3
RETRY_BACKOFF = 2.0

# The classic Reciprocal Rank Fusion constant. A first-place hit in one ranking
# alone is worth 1/(60+1). Used to explain observed score ties.
RRF_K = 60.0

# --------------------------------------------------------------------------
# Corpus documents: the ground truth the question bank points at.
# IDs captured from `SELECT id, filename FROM rag_documents`.
# --------------------------------------------------------------------------

DOC = {
    "anatomie": "01a1a6d7-4f8a-7669-af54-e30506900376",
    "respiratoire": "01a1a6d7-51cf-711f-ad56-a7800ab4f862",
    "antibiotiques": "01a1a6d7-53f7-72aa-862c-c0701f46f225",
    "neurologique": "01a1a6d7-55cc-76bd-9390-0e6c7a59f642",
    "hemoglobine": "01a1a6d7-57bb-7445-aa52-5a31645abd72",
    "embryologie": "01a1a6d7-599a-7765-b517-2d4a0e1d6b96",
    "virus": "01a1a6d7-5b8b-77ce-af8e-210dd583edd9",
    "coagulation": "01a1a6d7-5d6b-7271-9ca7-26a94f37b5e3",
    "immunologie": "01a1a6d7-5f5a-7360-900a-6e38828d78e6",
    "nutrition": "01a1a6d7-6147-7435-aaf7-27ccec9652df",
    "cryogenic": "01a1a6fa-ad41-750f-8320-a20fd30e8516",
    "satellite": "01a1a6fa-af42-70d4-b3e4-36d12571c766",
    "mycology": "01a1a6fa-b197-71a3-859e-d2c7e5452115",
    "lexicon": "01a1a6fa-b3e6-77d0-a284-a2f45667f2d7",
    "railway": "01a1a6fa-b60a-7401-9781-3899179b08b4",
    "migrations": "01a1a6fa-b7dc-73c9-9798-3adc4b752646",
    "deepsea": "01a1a6fa-ba00-7374-bb49-d0ea82ae7725",
    "archival": "01a1a6fa-bc08-70b9-94db-2adbbab6d48d",
    "asteroid": "01a1a6fa-bddf-7685-8ff8-28c9ed716517",
    "fermentation": "01a1a6fa-bfe4-7527-83d1-d7edc08d45d6",
}

FILENAME = {
    "anatomie": "1/01-anatomie-cardiaque.md",
    "respiratoire": "1/02-physiologie-respiratoire.md",
    "antibiotiques": "1/03-pharmacologie-antibiotiques.md",
    "neurologique": "1/04-semiologie-neurologique.md",
    "hemoglobine": "1/05-biochimie-hemoglobine.md",
    "embryologie": "1/06-embryologie-developpement.md",
    "virus": "1/07-microbiologie-virus.md",
    "coagulation": "1/08-hematologie-coagulation.md",
    "immunologie": "1/09-immunologie-systeme-immunitaire.md",
    "nutrition": "1/10-nutrition-metabolisme.md",
    "cryogenic": "2/01-cryogenic-logistics.md",
    "satellite": "2/02-satellite-telemetry.md",
    "mycology": "2/03-mycology-field-notes.md",
    "lexicon": "2/04-invented-lexicon.md",
    "railway": "2/05-railway-timetable.md",
    "migrations": "2/06-database-migrations.md",
    "deepsea": "2/07-deep-sea-catalogue.md",
    "archival": "2/08-archival-manuscripts.md",
    "asteroid": "2/09-asteroid-tracking.md",
    "fermentation": "2/10-fermentation-batches.md",
}

# rag_modules table: slug -> id
MODULE = {
    "test": "01a1a6cd-8f50-721a-b02c-8edc2d656206",
    "random": "01a1a6ef-460a-71bb-860a-f04d63c4742f",
}

DOC_MODULE = {
    key: ("test" if key in {"anatomie", "respiratoire", "antibiotiques", "neurologique",
                            "hemoglobine", "embryologie", "virus", "coagulation",
                            "immunologie", "nutrition"} else "random")
    for key in DOC
}


# --------------------------------------------------------------------------
# Question bank
#
# Every question below was written by reading the named document. `must_contain`
# holds substrings that literally appear in that document, so "answerable" is a
# mechanical property, not an assertion. `doc` is the ground-truth document.
#
# scope:
#   "module" -> the natural in-app search: module_id = the doc's module.
#               This is the PRIMARY metric: it isolates retrieval quality from
#               module-scoping decisions.
#   "global" -> no module filter at all; retrieval across all 20 documents.
#               This is where "cross-document ranking" is actually measured.
#
# Each question is evaluated in BOTH scopes, so the report always has both.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Question:
    qid: int
    text: str
    doc: str
    must_contain: tuple[str, ...]
    note: str = ""


QUESTIONS: tuple[Question, ...] = (
    # ---- 1/ medical French --------------------------------------------------
    Question(1, "Quelles sont les quatre cavités du cœur et l'épaisseur de la paroi du ventricule gauche ?",
             "anatomie", ("Oreillette droite", "Ventricule droit", "Oreillette gauche", "Ventricule gauche",
                          "10 à 15 mm"),
             "4 cavities + wall thickness; high-similarity French medical text"),
    Question(2, "Quel est le rôle du nœud sino-auriculaire et quelle est sa fréquence en battements par minute ?",
             "anatomie", ("nœud sino-auriculaire", "60 à 90 battements"),
             "pacemaker facts, single section"),
    Question(3, "D'où naissent les artères coronaires et que vascularise l'artère coronaire droite ?",
             "anatomie", ("sinus de Valsalva", "branche interventriculaire postérieure"),
             "coronary anatomy"),
    Question(4, "Quels sont les volumes et capacités pulmonaires de l'adulte en millilitres ?",
             "respiratoire", ("Capacité vitale", "4600 mL", "5800 mL"),
             "respiratory volumes; expects module-local hit"),
    Question(5, "Sous quelles formes le dioxyde de carbone est-il transporté dans le sang ?",
             "respiratoire", ("bicarbonate", "70%", "anhydrase carbonique"),
             "CO2 transport percentages"),
    Question(6, "Quel est le mécanisme d'action des bêta-lactamines sur la paroi bactérienne ?",
             "antibiotiques", ("bêta-lactamines", "transpeptidases", "peptidoglycane"),
             "antibiotic mechanism"),
    Question(7, "Sur quelles sous-unités ribosomiques agissent les aminoglycosides et les macrolides ?",
             "antibiotiques", ("30S", "50S"),
             "ribosome subunit targeting; two facts in one answer"),
    Question(8, "Quelle est la différence clinique entre l'aphasie de Broca et l'aphasie de Wernicke ?",
             "neurologique", ("aphasie de Broca", "aphasie de Wernicke"),
             "aphasia differential"),
    Question(9, "Que traduit le signe de Babinski et comment reconnaître une atteinte centrale ?",
             "neurologique", ("Babinski", "voie pyramidale"),
             "Babinski / central lesion"),
    Question(10, "Quelle est la structure de l'hémoglobine et quelle est la valeur normale de la P50 ?",
             "hemoglobine", ("tétramère", "27 mmHg"),
             "haemoglobin structure + P50"),
    Question(11, "Comment les anémies sont-elles classées selon le VGM ?",
             "hemoglobine", ("microcytaires", "normocytaires", "macrocytaires"),
             "anaemia classification; multiple section keywords"),
    Question(12, "Quand a lieu la nidation et quels sont les trois feuillets embryonnaires de la gastrulation ?",
             "embryologie", ("nidation", "ectoblaste", "mésoblaste", "endoblaste"),
             "implantation + germ layers"),
    Question(13, "Quelles sont les étapes du cycle de réplication virale ?",
             "virus", ("adsorption", "pénétration", "décapsidation", "assemblage", "libération"),
             "viral replication cycle; long enumerated answer"),
    Question(14, "Quel est le mécanisme d'action de la warfarine et des anticoagulants oraux directs ?",
             "coagulation", ("antivitamines K", "facteur Xa", "thrombine"),
             "anticoagulants; must land in 08-hematologie"),
    Question(15, "Quelles sont les cinq classes d'immunoglobulines et où trouve-t-on les IgA ?",
             "immunologie", ("IgM", "IgG", "IgA", "IgE", "IgD"),
             "immunoglobulin classes"),
    Question(16, "Quels sont les quatre types de réactions d'hypersensibilité ?",
             "immunologie", ("anaphylactique", "cytotoxique", "complexes immuns", "retardée"),
             "hypersensitivity types"),
    Question(17, "Combien de kcal apportent les glucides, les lipides et les protéines par gramme ?",
             "nutrition", ("4 kcal", "9 kcal"),
             "macronutrient energy values"),
    Question(18, "Quel IMC définit l'obésité et quels sont les troubles nutritionnels décrits ?",
             "nutrition", ("supérieur ou égal à 30", "obésité", "dénutrition"),
             "BMI thresholds"),

    # ---- 2/ non-medical English + French -----------------------------------
    Question(19, "Which container's vacuum seal failed and how many vials went unaccounted for?",
             "cryogenic", ("ZX-5510-QM", "15 vials unaccounted", "ALM-7741-P"),
             "cryogenic incident; near-duplicate container IDs are the trap"),
    Question(20, "What is the downlink frequency of ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842?",
             "satellite", ("2.2471 GHz", "QPSK"),
             "satellite table lookup; long near-duplicate IDs"),
    Question(21, "What is the spore count per square centimetre for sample MYC-3321-QQ and which species is it?",
             "mycology", ("MYC-3321-QQ", "14 882", "septentrionalis"),
             "mycology French; near-duplicate sample IDs"),
    Question(22, "What does the invented word velocitraptorian mean and what is its lexical identifier?",
             "lexicon", ("velocitraptorian", "37 %", "LEX-8842-VELOCIRAPTORIAN-ULTRA"),
             "invented lexicon; pure lexical term"),
    Question(23, "What time does TGV-8842-REGIONAL-EXPRESS depart and from which platform?",
             "railway", ("06:42", "voie 9"),
             "railway timetable French; near-duplicate train IDs"),
    Question(24, "What did migration 20261104000009_rag_embedding_1024 change?",
             "migrations", ("20261104000009_rag_embedding_1024", "vector(1024)", "m = 16"),
             "DB migration notes; long near-duplicate migration IDs"),
    Question(25, "What is the body length of specimen DS-4472-BL and at what depth was it collected?",
             "deepsea", ("DS-4472-BL", "18.7 cm", "4,812 m"),
             "deep-sea catalogue; near-duplicate catalogue numbers"),
    Question(26, "What is the cote of the Latin manuscript dated 1473 and how many folios does it have?",
             "archival", ("MS-LATIN-8842-BIS-FOLIO-217R", "1473", "217"),
             "archival manuscripts French; BIS suffix trap"),
    Question(27, "What is the semi-major axis and period of asteroid 2026 QR-4472-OMEGA-PRIME-8842?",
             "asteroid", ("2.771 AU", "1,842.7"),
             "asteroid tracking; near-duplicate designations"),
    Question(28, "What final gravity and pH did batch BREW-8842-ABV-ULTRA-9903-OMEGA reach?",
             "fermentation", ("1.012", "4.37"),
             "fermentation batches; near-duplicate batch IDs"),
)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

def _fold(text: str) -> str:
    """Casefold + strip accents so French matching is robust to encoding noise."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("œ", "oe").replace("Œ", "OE")
    return text.casefold()


def _ascii_sanitize(text: str) -> str:
    """Return the mojibake fingerprint of a string, if it looks double-encoded.

    UTF-8 bytes read as Latin-1 produce runs such as "Ã©" or "Å“". A healthy
    UTF-8 payload never contains those sequences.
    """
    markers = ("Ã", "Â", "Å", "â")
    return "".join(m for m in markers if m in text)


def _quote_breakdown(text: str) -> dict[str, Any]:
    """Classify what fraction of the text survives folding, and how much noise."""
    folded = _fold(text)
    ascii_letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    non_ascii = sum(1 for ch in text if not ch.isascii())
    return {
        "chars": len(text),
        "ascii_letters": ascii_letters,
        "non_ascii_chars": non_ascii,
        "mojibake_markers": _ascii_sanitize(text),
        "has_mojibake": bool(_ascii_sanitize(text)),
        "folded_has_mojibake": bool(_ascii_sanitize(folded)),
    }


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------

class ApiError(RuntimeError):
    """Carries the verbatim HTTP status and body for the report."""

    def __init__(self, message: str, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class Client:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.session = requests.Session()
        self.token: str | None = None

    def _post(self, path: str, payload: dict[str, Any], auth: bool = True,
              timeout: float = REQUEST_TIMEOUT) -> requests.Response:
        headers = {"Content-Type": "application/json"}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        last_exc: Exception | None = None
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                return self.session.post(self.base + path, json=payload, headers=headers,
                                         timeout=timeout)
            except requests.RequestException as exc:  # network-level failure
                last_exc = exc
                if attempt < RETRY_ATTEMPTS:
                    time.sleep(RETRY_BACKOFF * attempt)
        raise ApiError(f"POST {path} failed after {RETRY_ATTEMPTS} attempts: {last_exc!r}")

    def health(self) -> dict[str, Any]:
        try:
            r = self.session.get(self.base + "/health", timeout=10)
            return {"ok": r.status_code < 400, "status": r.status_code, "body": r.text[:400]}
        except requests.RequestException as exc:
            return {"ok": False, "status": None, "body": repr(exc)}

    def authenticate(self) -> dict[str, Any]:
        """Register the eval account, or log in if it already exists."""
        attempts: list[dict[str, Any]] = []
        reg = self._post(REGISTER_PATH, {"email": EVAL_EMAIL, "password": EVAL_PASSWORD,
                                         "full_name": EVAL_NAME}, auth=False)
        attempts.append({"path": REGISTER_PATH, "status": reg.status_code,
                         "body": reg.text[:600]})
        if reg.status_code < 400:
            data = reg.json()
            self.token = data.get("access_token")
            return {"method": "register", "attempts": attempts,
                    "user": _summarize_user(data.get("user", {}))}

        # Registration refused (409 duplicate, or demand-register gating) -> login.
        login = self._post(LOGIN_PATH, {"email": EVAL_EMAIL, "password": EVAL_PASSWORD},
                           auth=False)
        attempts.append({"path": LOGIN_PATH, "status": login.status_code,
                         "body": login.text[:600]})
        if login.status_code < 400:
            data = login.json()
            self.token = data.get("access_token")
            return {"method": "login", "attempts": attempts,
                    "user": _summarize_user(data.get("user", {}))}
        raise ApiError(f"Could not authenticate eval account. Attempts: {json.dumps(attempts)}",
                       status=login.status_code, body=login.text[:2000])

    def search(self, query: str, limit: int = 10, module_id: str | None = None,
               document_id: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        payload: dict[str, Any] = {"query": query, "limit": limit}
        if module_id:
            payload["module_id"] = module_id
        if document_id:
            payload["document_id"] = document_id
        t0 = time.perf_counter()
        r = self._post(SEARCH_PATH, payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        meta = {"status": r.status_code, "elapsed_ms": elapsed_ms, "request": payload}
        if r.status_code >= 400:
            meta["error_body"] = r.text[:2000]
            raise ApiError(f"POST {SEARCH_PATH} -> HTTP {r.status_code}: {r.text[:500]}",
                           status=r.status_code, body=r.text[:2000])
        try:
            hits = r.json()
        except ValueError as exc:
            meta["error_body"] = r.text[:2000]
            raise ApiError(f"POST {SEARCH_PATH} returned non-JSON: {exc}", status=r.status_code,
                           body=r.text[:2000])
        if not isinstance(hits, list):
            meta["error_body"] = json.dumps(hits)[:2000]
            raise ApiError(f"POST {SEARCH_PATH} returned {type(hits).__name__}, expected list",
                           status=r.status_code, body=json.dumps(hits)[:2000])
        return hits, meta

    def list_documents(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = self.session.get(self.base + "/api/v1/rag/documents", headers=headers, timeout=30)
        except requests.RequestException as exc:
            return [], {"status": None, "error": repr(exc)}
        meta = {"status": r.status_code}
        if r.status_code >= 400:
            meta["error_body"] = r.text[:1000]
            return [], meta
        return r.json(), meta


def _summarize_user(user: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "email", "role", "plan", "has_access", "is_accredited",
            "access_status", "accreditation_status")
    return {k: user.get(k) for k in keys}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

@dataclass
class QueryResult:
    qid: int
    scope: str
    query: str
    doc: str
    expected_filename: str
    module: str
    rep: int
    hits: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ranks(self) -> list[int]:
        """1-based rank positions where the ground-truth doc appears."""
        out = []
        for i, h in enumerate(self.hits):
            if h.get("document_id") == DOC[self.doc]:
                out.append(i + 1)
        return out

    @property
    def first_rank(self) -> int | None:
        r = self.ranks
        return r[0] if r else None

    @property
    def scores(self) -> list[float]:
        return [float(h.get("rrf_score", 0.0)) for h in self.hits]

    @property
    def distinct_scores(self) -> int:
        # Round to guard against float formatting noise in JSON round-trips.
        return len({round(s, 12) for s in self.scores})

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid, "scope": self.scope, "query": self.query,
            "expected_document_id": DOC[self.doc], "expected_filename": self.expected_filename,
            "module_slug": self.module, "rep": self.rep,
            "first_rank": self.first_rank, "ranks": self.ranks,
            "error": self.error, "request_meta": self.meta,
            "hits": [
                {
                    "rank": i + 1,
                    "document_id": h.get("document_id"),
                    "filename": _filename_for_doc(h.get("document_id")),
                    "is_expected": h.get("document_id") == DOC[self.doc],
                    "rrf_score": h.get("rrf_score"),
                    "section_title": h.get("section_title"),
                    "parent_chunk_id": h.get("parent_chunk_id"),
                    "child_id": h.get("child_id"),
                    "matched_chunk_head": (h.get("matched_chunk") or "")[:160],
                }
                for i, h in enumerate(self.hits)
            ],
        }


_DOC_TO_KEY = {v: k for k, v in DOC.items()}


def _filename_for_doc(doc_id: str | None) -> str | None:
    key = _DOC_TO_KEY.get(doc_id or "")
    return FILENAME.get(key) if key else None


def _recall_at(ranks: list[int | None], k: int) -> float:
    """Fraction of queries whose ground-truth doc is within the top k."""
    if not ranks:
        return float("nan")
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def _mrr(ranks: list[int | None]) -> float:
    vals = [1.0 / r for r in ranks if r is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def _rank_bucket(rank: int | None, k: int = 5) -> str:
    if rank is None:
        return "miss"        # not returned at all in the requested window
    if rank == 1:
        return "rank1"
    if rank <= 3:
        return "rank2-3"
    if rank <= k:
        return "rank4-5"
    return "beyond"


def _tie_rate(results: list[QueryResult]) -> float:
    """Fraction of queries whose returned scores contain at least one duplicate."""
    if not results:
        return float("nan")
    tied = sum(1 for r in results if r.distinct_scores < len(r.scores))
    return tied / len(results)


def _score_fingerprint(results: list[QueryResult]) -> dict[str, Any]:
    """Count how many returned scores sit exactly at the 1/(k+1) RRF values.

    A healthy fused ranker spreads scores continuously. A collapsed one puts a
    large mass exactly on 1/(60+1), 2/(60+2), ... because each ranking's
    first-place contribution is 1/(60+1) and nothing else separates documents.
    """
    total = 0
    at_rank1 = 0
    top_rank1 = 0          # top hit is exactly 1/(60+1)
    frac_rank1 = 0         # exactly the canonical 0.01639344262295082
    target = 1.0 / (RRF_K + 1.0)
    for r in results:
        if not r.scores:
            continue
        total += len(r.scores)
        for s in r.scores:
            if abs(s - target) < 1e-12:
                at_rank1 += 1
        if abs(r.scores[0] - target) < 1e-12:
            top_rank1 += 1
            frac_rank1 += 1
    return {
        "scores_observed": total,
        "scores_equal_to_1_over_61": at_rank1,
        "pct_equal_to_1_over_61": round(100.0 * at_rank1 / total, 2) if total else None,
        "queries_whose_top_hit_is_1_over_61": top_rank1,
        "n_queries": len([r for r in results if r.scores]),
        "rrf_k": RRF_K,
        "rrf_1_over_k1": target,
    }


def _aggregate(results: list[QueryResult], k: int = 5) -> dict[str, Any]:
    ranks = [r.first_rank for r in results]
    buckets = {"rank1": 0, "rank2-3": 0, "rank4-5": 0, "beyond": 0, "miss": 0}
    for r in results:
        buckets[_rank_bucket(r.first_rank, k)] += 1
    errors = [r for r in results if r.error]
    return {
        "n_queries": len(results),
        "n_errors": len(errors),
        "recall_at_1": _recall_at(ranks, 1),
        "recall_at_3": _recall_at(ranks, 3),
        "recall_at_5": _recall_at(ranks, 5),
        "mrr": _mrr(ranks),
        "tie_rate": _tie_rate(results),
        "rank_buckets": buckets,
        "scores": _score_fingerprint(results),
        "latency_ms": {
            "median": _median([r.meta.get("elapsed_ms") for r in results if r.meta.get("elapsed_ms") is not None]),
            "max": _max([r.meta.get("elapsed_ms") for r in results if r.meta.get("elapsed_ms") is not None]),
        },
    }


def _median(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 1) if vals else None


def _max(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(max(vals), 1) if vals else None


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict[str, Any]:
    qs = [q for q in QUESTIONS if not args.only or q.qid in args.only]
    if not qs:
        raise SystemExit("No questions selected.")

    client = Client(args.api)
    started = datetime.now(timezone.utc).isoformat()

    health = client.health()
    if not health["ok"]:
        print(f"FATAL: backend not healthy at {args.api}: {health}", file=sys.stderr)
        raise SystemExit(2)

    auth = client.authenticate()

    # Documents visible to this account (sanity: are all 20 reachable?)
    docs, docs_meta = client.list_documents()

    results: list[QueryResult] = []
    total = len(qs) * len(args.scopes) * args.reps
    done = 0
    for q in qs:
        module_id = MODULE[DOC_MODULE[q.doc]]
        for scope in args.scopes:
            for rep in range(1, args.reps + 1):
                done += 1
                mid = module_id if scope == "module" else None
                label = f"[{done}/{total}] q{q.qid} {scope:6s} rep{rep}"
                print(f"{label} :: {q.text[:64]}", end="", flush=True)
                r = QueryResult(qid=q.qid, scope=scope, query=q.text, doc=q.doc,
                                expected_filename=FILENAME[q.doc],
                                module=DOC_MODULE[q.doc], rep=rep)
                try:
                    hits, meta = client.search(q.text, limit=args.limit, module_id=mid)
                    r.hits, r.meta = hits, meta
                    print(f"  -> first_rank={r.first_rank} distinct_scores={r.distinct_scores}/{len(hits)}")
                except ApiError as exc:
                    r.error = str(exc)
                    r.meta = {"status": exc.status, "error_body": exc.body}
                    print(f"  -> ERROR {exc.status}: {exc}")
                results.append(r)

    # Ensure expected documents are present in the index at all.
    present_docs = {d.get("id") for d in docs} if docs else set()
    missing = [FILENAME[k] for k, v in DOC.items() if present_docs and v not in present_docs]

    # Aggregate per scope, primary (rep 1 only so reps do not double-weight).
    per_scope: dict[str, Any] = {}
    for scope in args.scopes:
        primary = [r for r in results if r.scope == scope and r.rep == 1]
        reps_all = [r for r in results if r.scope == scope]
        agg = _aggregate(primary)
        if args.reps > 1:
            # stability: how often the same query returns the same first_rank
            by_q: dict[int, list[int | None]] = {}
            for r in reps_all:
                by_q.setdefault(r.qid, []).append(r.first_rank)
            unstable = [qid for qid, rr in by_q.items() if len(set(rr)) > 1]
            agg["reps"] = args.reps
            agg["unstable_queries"] = unstable
            agg["stability"] = round(1.0 - len(unstable) / len(by_q), 4) if by_q else None
        per_scope[scope] = agg

    # Failure analysis: queries where the expected doc is not rank 1.
    failures = []
    for r in results:
        if r.rep != 1 or r.error:
            continue
        if r.first_rank != 1:
            failures.append({
                "qid": r.qid, "scope": r.scope, "query": r.query,
                "expected_filename": r.expected_filename,
                "first_rank": r.first_rank,
                "top_hit_filename": _filename_for_doc(r.hits[0].get("document_id")) if r.hits else None,
                "top_hit_document_id": r.hits[0].get("document_id") if r.hits else None,
                "top_hit_score": r.hits[0].get("rrf_score") if r.hits else None,
            })

    errors = [{"qid": r.qid, "scope": r.scope, "rep": r.rep, "error": r.error,
               "error_body": r.meta.get("error_body")} for r in results if r.error]

    report = {
        "harness": {
            "label": args.label,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "api": args.api,
            "search_path": SEARCH_PATH,
            "limit": args.limit,
            "reps": args.reps,
            "scopes": args.scopes,
            "n_questions": len(qs),
            "rrf_k": RRF_K,
            "python": sys.version.split()[0],
            "questions_sha": _bank_sha(),
            "corpus_dir": str(CORPUS_DIR),
        },
        "environment": {
            "health": health,
            "auth": auth,
            "documents_list": {"count": len(docs), "meta": docs_meta},
            "expected_documents_missing_from_list": missing,
        },
        "summary": per_scope,
        "questions": [q.__dict__ for q in qs],
        "results": [r.to_dict() for r in results],
        "failures": failures,
        "errors": errors,
    }
    return report


def _bank_sha() -> str:
    import hashlib
    blob = json.dumps([q.__dict__ for q in QUESTIONS], sort_keys=True, default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def _pct(v: float | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100.0 * v:.1f}%"


def _num(v: float | None, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(header)]
    lines = ["| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(header)) + " |",
             "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(header))) + " |")
    return "\n".join(lines)


def write_report(report: dict[str, Any], path: Path) -> None:
    h = report["harness"]
    env = report["environment"]
    summary = report["summary"]
    results = report["results"]

    out: list[str] = []
    out.append(f"# RAG retrieval evaluation — {h['label']}")
    out.append("")
    out.append(f"- API: `{h['api']}{h['search_path']}`")
    out.append(f"- Run started: {h['started_at']}  ·  finished: {h['finished_at']}")
    out.append(f"- Questions: {h['n_questions']}  ·  limit={h['limit']}  ·  reps={h['reps']}"
               f"  ·  scopes={h['scopes']}")
    out.append(f"- Question bank SHA-256 (first 16 hex): `{h['questions_sha']}`")
    out.append("")

    # ---- headline -------------------------------------------------------
    out.append("## Headline metrics")
    out.append("")
    out.append("`module` = search filtered to the document's own module (the natural in-app"
               " search). `global` = no module filter, i.e. cross-document ranking.")
    out.append("")
    rows = []
    for scope in h["scopes"]:
        s = summary[scope]
        rows.append([scope, str(s["n_queries"]), _pct(s["recall_at_1"]), _pct(s["recall_at_3"]),
                     _pct(s["recall_at_5"]), _num(s["mrr"]), _pct(s["tie_rate"]),
                     str(s["n_errors"])])
    out.append(_table(rows, ["scope", "n", "Recall@1", "Recall@3", "Recall@5", "MRR",
                             "tie rate", "errors"]))
    out.append("")

    # ---- score collapse evidence ---------------------------------------
    out.append("## Score distribution / RRF collapse evidence")
    out.append("")
    out.append(f"RRF constant k={h['rrf_k']}; a single ranking's first place contributes "
               f"1/(k+1) = **{_num(1.0 / (h['rrf_k'] + 1.0), 12)}**.")
    out.append("")
    rows = []
    for scope in h["scopes"]:
        sc = summary[scope]["scores"]
        rows.append([scope, str(sc["scores_observed"]), str(sc["scores_equal_to_1_over_61"]),
                     _pct(None if sc["pct_equal_to_1_over_61"] is None else sc["pct_equal_to_1_over_61"] / 100.0),
                     f"{sc['queries_whose_top_hit_is_1_over_61']}/{sc['n_queries']}"])
    out.append(_table(rows, ["scope", "scores seen", "scores == 1/(60+1)", "share",
                             "queries with top hit == 1/(60+1)"]))
    out.append("")

    # ---- per-question table ---------------------------------------------
    out.append("## Per-question results (rep 1)")
    out.append("")
    by_scope: dict[str, dict[int, dict[str, Any]]] = {s: {} for s in h["scopes"]}
    for r in results:
        if r["rep"] == 1:
            by_scope[r["scope"]][r["qid"]] = r
    header = ["qid", "expected document"]
    for scope in h["scopes"]:
        header += [f"{scope}: rank", f"{scope}: score", f"{scope}: top hit"]
    rows = []
    for qid in sorted(by_scope[h["scopes"][0]]):
        base = by_scope[h["scopes"][0]][qid]
        row = [str(qid), Path(base["expected_filename"]).name]
        for scope in h["scopes"]:
            r = by_scope[scope].get(qid)
            if r is None:
                row += ["-", "-", "-"]
            elif r["error"]:
                row += ["ERR", "-", "-"]
            else:
                top = r["hits"][0] if r["hits"] else {}
                row += [str(r["first_rank"]) if r["first_rank"] else "miss",
                        _num(top.get("rrf_score"), 6),
                        Path(top.get("filename") or "?").name]
        rows.append(row)
    out.append(_table(rows, header))
    out.append("")

    # ---- failures -------------------------------------------------------
    out.append(f"## Failures — expected document not ranked #1 ({len(report['failures'])} of "
               f"{sum(1 for r in results if r['rep'] == 1 and not r['error'])} query-scopes)")
    out.append("")
    if report["failures"]:
        rows = []
        for f in report["failures"]:
            rows.append([f["scope"], str(f["qid"]), Path(f["expected_filename"]).name,
                         "miss" if f["first_rank"] is None else str(f["first_rank"]),
                         Path(f["top_hit_filename"]).name if f["top_hit_filename"] else "?",
                         _num(f["top_hit_score"], 6), f["query"][:70]])
        out.append(_table(rows, ["scope", "qid", "expected", "rank", "returned #1", "score", "query"]))
    else:
        out.append("None — every query returned its expected document first in both scopes.")
    out.append("")

    # ---- errors verbatim ------------------------------------------------
    out.append(f"## Errors ({len(report['errors'])})")
    out.append("")
    if report["errors"]:
        out.append("Recorded verbatim; not smoothed.")
        out.append("")
        for e in report["errors"]:
            out.append(f"- `{e['scope']}` q{e['qid']} rep{e['rep']}: `{e['error']}`")
            if e.get("error_body"):
                out.append("")
                out.append("  ```")
                out.append("  " + e["error_body"].replace("\n", "\n  ")[:1500])
                out.append("  ```")
    else:
        out.append("None — every request returned HTTP 200 with a JSON array.")
    out.append("")

    # ---- document reachability ------------------------------------------
    out.append("## Document visibility sanity check")
    out.append("")
    dl = env["documents_list"]
    out.append(f"- `GET /api/v1/rag/documents` returned **{dl['count']}** documents "
               f"(HTTP {dl['meta'].get('status')}).")
    missing = env["expected_documents_missing_from_list"]
    if missing:
        out.append(f"- Expected documents NOT visible to this account: {', '.join(missing)}")
    elif dl["count"] == 0:
        out.append("- The listing is empty; this is reported as an access/visibility defect.")
    else:
        out.append("- All 20 expected documents are visible to this account.")
    out.append("")

    # ---- auth -----------------------------------------------------------
    u = env["auth"].get("user") or {}
    out.append("## Authentication used")
    out.append("")
    out.append(f"- Method: `{env['auth'].get('method')}`  ·  email: `{u.get('email')}`"
               f"  ·  role: `{u.get('role')}`  ·  plan: `{u.get('plan')}`")
    out.append(f"- has_access: `{u.get('has_access')}`  ·  access_status: `{u.get('access_status')}`"
               f"  ·  accreditation_status: `{u.get('accreditation_status')}`")
    out.append("")

    # ---- per-question raw view ------------------------------------------
    out.append("## Raw per-question detail (rep 1, all scopes)")
    out.append("")
    for qid in sorted(by_scope[h["scopes"][0]]):
        base = by_scope[h["scopes"][0]][qid]
        out.append(f"### q{qid} — `{Path(base['expected_filename']).name}`"
                   f" (module `{base['module_slug']}`)")
        out.append("")
        out.append(f"> {base['query']}")
        out.append("")
        for scope in h["scopes"]:
            r = by_scope[scope].get(qid)
            if r is None:
                continue
            if r["error"]:
                out.append(f"- **{scope}**: ERROR — `{r['error']}`")
                continue
            if not r["hits"]:
                out.append(f"- **{scope}**: returned an empty list")
                continue
            out.append(f"- **{scope}** — expected doc at rank "
                       f"{r['first_rank'] if r['first_rank'] else 'MISS'} "
                       f"({len(r['hits'])} hits, {len({round(h['rrf_score'], 12) for h in r['hits']})}"
                       f" distinct scores):")
            for hit in r["hits"]:
                mark = " <-- EXPECTED" if hit["is_expected"] else ""
                out.append(f"  {hit['rank']}. `{_num(hit['rrf_score'], 12)}` "
                           f"{(Path(hit['filename']).name if hit['filename'] else hit['document_id'])}"
                           f"{mark}")
        out.append("")

    path.write_text("\n".join(out), encoding="utf-8")


# --------------------------------------------------------------------------
# Compare
# --------------------------------------------------------------------------

def compare(current: dict[str, Any], previous: dict[str, Any]) -> str:
    out = ["## Side-by-side comparison", ""]
    out.append(f"Previous: **{previous['harness']['label']}** ({previous['harness']['started_at']})")
    out.append(f"Current:  **{current['harness']['label']}** ({current['harness']['started_at']})")
    out.append("")
    header = ["scope", "metric", "previous", "current", "delta"]
    rows = []
    scopes = [s for s in current["harness"]["scopes"] if s in previous["summary"]]
    for scope in scopes:
        for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr", "tie_rate"):
            a = previous["summary"][scope].get(key)
            b = current["summary"][scope].get(key)
            if key == "mrr":
                delta = "n/a" if a is None or b is None else f"{b - a:+.4f}"
                rows.append([scope, "MRR", _num(a), _num(b), delta])
            else:
                delta = "n/a" if a is None or b is None else f"{100.0 * (b - a):+.1f} pp"
                rows.append([scope, key.replace("_", "@").replace("at", "Recall@").replace("tie@rate", "tie rate"),
                             _pct(a), _pct(b), delta])
    out.append(_table(rows, header))
    out.append("")

    # Score-collapse comparison
    out.append("### RRF collapse")
    out.append("")
    rows = []
    for scope in scopes:
        a = previous["summary"][scope].get("scores", {})
        b = current["summary"][scope].get("scores", {})
        rows.append([scope,
                     _pct(None if a.get("pct_equal_to_1_over_61") is None else a["pct_equal_to_1_over_61"] / 100.0),
                     _pct(None if b.get("pct_equal_to_1_over_61") is None else b["pct_equal_to_1_over_61"] / 100.0),
                     f"{a.get('queries_whose_top_hit_is_1_over_61')} -> {b.get('queries_whose_top_hit_is_1_over_61')}"])
    out.append(_table(rows, ["scope", "share of scores == 1/(60+1) prev",
                             "share == 1/(60+1) now", "top-hit-at-1/61 count"]))
    out.append("")

    # Per-question movement
    out.append("### Per-question rank movement")
    out.append("")
    prev_map = {(r["scope"], r["qid"]): r for r in previous["results"] if r["rep"] == 1}
    rows = []
    for r in current["results"]:
        if r["rep"] != 1:
            continue
        p = prev_map.get((r["scope"], r["qid"]))
        if p is None:
            continue
        before = "ERR" if p["error"] else (str(p["first_rank"]) if p["first_rank"] else "miss")
        after = "ERR" if r["error"] else (str(r["first_rank"]) if r["first_rank"] else "miss")
        if before == after:
            continue
        rows.append([r["scope"], str(r["qid"]), Path(r["expected_filename"]).name, before, after,
                     "IMPROVED" if _rank_value(after) < _rank_value(before) else "REGRESSED"])
    if rows:
        out.append(_table(rows, ["scope", "qid", "expected", "before", "after", "verdict"]))
    else:
        out.append("No per-question rank changes.")
    out.append("")
    return "\n".join(out)


def _rank_value(s: str) -> float:
    if s in ("ERR", "miss"):
        return 999.0
    return float(s)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="RAG retrieval quality harness")
    ap.add_argument("--api", default=API_BASE)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--limit", type=int, default=10,
                    help="top-N requested from the API (needs >=5 for Recall@5)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--scopes", default="module,global")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--compare", default="", help="path to a previous run JSON")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=str(EVAL_DIR))
    args = ap.parse_args()
    args.scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    args.only = {int(x) for x in args.only.split(",") if x.strip()}

    if args.dry_run:
        print(f"{len(QUESTIONS)} questions:")
        for q in QUESTIONS:
            print(f"  q{q.qid:2d} [{DOC_MODULE[q.doc]:6s}] {Path(FILENAME[q.doc]).name:38s} {q.text}")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = run(args)
    except SystemExit:
        raise
    except ApiError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    json_path = out_dir / f"{args.label}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {json_path}")

    md_path = out_dir / f"report-{args.label}.md"
    write_report(report, md_path)
    print(f"Wrote {md_path}")

    previous = None
    if args.compare:
        cmp_path = Path(args.compare)
        if not cmp_path.is_absolute():
            cmp_path = out_dir / cmp_path
        previous = json.loads(cmp_path.read_text(encoding="utf-8"))
        comparison = compare(report, previous)
        cmp_md = out_dir / "comparison.md"
        cmp_md.write_text(comparison, encoding="utf-8")
        with md_path.open("a", encoding="utf-8") as fh:
            fh.write("\n" + comparison)
        print(f"Wrote {cmp_md}")

    # ---- console summary ------------------------------------------------
    print("\n" + "=" * 78)
    print("RAG RETRIEVAL EVALUATION — SIDE-BY-SIDE SUMMARY")
    print("=" * 78)
    scopes = report["harness"]["scopes"]
    header = f"{'metric':<12}"
    for s in scopes:
        header += f" {s + ' (prev)':>18} {s + ' (now)':>16}"
    if previous:
        print(header)
        for key, label in (("recall_at_1", "Recall@1"), ("recall_at_3", "Recall@3"),
                           ("recall_at_5", "Recall@5"), ("mrr", "MRR"), ("tie_rate", "tie rate")):
            line = f"{label:<12}"
            for s in scopes:
                a = previous["summary"].get(s, {}).get(key)
                b = report["summary"][s].get(key)
                fmt = (lambda v: _num(v)) if key == "mrr" else _pct
                line += f" {fmt(a):>18} {fmt(b):>16}"
            print(line)
    else:
        print(f"{'metric':<12}" + "".join(f" {s:>18}" for s in scopes))
        for key, label in (("recall_at_1", "Recall@1"), ("recall_at_3", "Recall@3"),
                           ("recall_at_5", "Recall@5"), ("mrr", "MRR"), ("tie_rate", "tie rate")):
            line = f"{label:<12}"
            for s in scopes:
                b = report["summary"][s].get(key)
                fmt = (lambda v: _num(v)) if key == "mrr" else _pct
                line += f" {fmt(b):>18}"
            print(line)
    print("-" * 78)
    for s in scopes:
        sc = report["summary"][s]["scores"]
        print(f"{s:6s}: {sc['scores_equal_to_1_over_61']}/{sc['scores_observed']} returned scores "
              f"are exactly 1/(60+1)={_num(1.0 / 61.0, 12)} "
              f"({sc['pct_equal_to_1_over_61']}%); "
              f"{sc['queries_whose_top_hit_is_1_over_61']}/{sc['n_queries']} queries top out at that value")
    print("-" * 78)
    print(f"errors: {len(report['errors'])}   failures: {len(report['failures'])}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
