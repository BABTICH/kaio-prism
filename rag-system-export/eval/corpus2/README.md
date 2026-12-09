# Corpus "2" retrieval-quality harness

Measures retrieval quality and abstention behaviour on **corpus `2` only** —
`rag test/2/`, the 10 synthetic non-medical markdown documents written to break a
RAG system whose retrieval is "close enough":

| Doc | Stressor |
|---|---|
| `01-cryogenic-logistics.md` | verbose chain-of-custody IDs, CN-8842-KL vs CN-8843-KL, alarm IDs sharing `-P` |
| `02-satellite-telemetry.md` | ORBITALIS names differing only by `PRIME`/`SECONDARY`, burst IDs incrementing by one |
| `03-mycology-field-notes.md` | MYC-3321-QQ vs MYC-3322-QQ, 15-letter unbreakable binomials, French accents |
| `04-invented-lexicon.md` | invented vocabulary, LEX-8842…LEX-8846 run, `LEX-88420` trap |
| `05-railway-timetable.md` | TGV/TER IDs differing by one digit, station names differing by suffix |
| `06-database-migrations.md` | 14-digit migration stamps, 78-char index, 52-char table |
| `07-deep-sea-catalogue.md` | DS-4471-BL vs DS-4472-BL, hypothetical distractor species |
| `08-archival-manuscripts.md` | MS-LATIN-8842 vs -8843 BIS shelfmarks, 217R vs 217V |
| `09-asteroid-tracking.md` | 2026 QR-4471 vs 4472, PRIME vs SECONDARY, transposed-digit typo |
| `10-fermentation-batches.md` | BREW-8842 vs BREW-8843 batches, BRW-4471-FG vs BRW-4472-FG |

This is a **separate** harness from `rag-eval/run_eval.py` (which scores the mixed
medical + synthetic corpus). Both use the same API contract and the same honesty
rules; they are not interchangeable and their numbers must not be compared.

## Files

| File | What it is |
|---|---|
| `golden.jsonl` | **40 answerable questions, 4 per document.** 20 French / 20 English; difficulty `identifier` 14, `semantic` 14, `lexical` 12. Every `must_contain` string (79 in total) is verified verbatim against its own document before any run. |
| `adversarial.jsonl` | **20 questions whose answers are deliberately absent.** 5 per trap kind. |
| `run_corpus2.py` | PEP 723 harness (run with `uv`). |

Every question was derived by reading the documents; none was invented, and no
`must_contain` string was written from memory — each was grepped in its file first.

## Usage

```powershell
# offline: validate both datasets against rag test/2/. No network, no DB, no token.
# Exits 0 only if every must_contain is present AND no adversarial id exists.
uv run rag-eval/corpus2/run_corpus2.py --dry-run

# against a running backend (the 10 documents must already be ingested)
uv run rag-eval/corpus2/run_corpus2.py --api http://127.0.0.1:8000 --label corpus2

# a subset
uv run rag-eval/corpus2/run_corpus2.py --only c2-g01,c2-a11
```

Measured mode writes `run-<label>.json` and `report-<label>.md` next to the script.

Exit codes: `0` the run completed (however poor the numbers), `1` the datasets do
not match the corpus, `2` infrastructure failure (API down, auth impossible, or
the corpus is not ingested — it refuses rather than scoring missing documents as 0).

## Metrics (exact definitions)

**Golden set** (answerable questions)

| Metric | Definition |
|---|---|
| `Recall@5` | Fraction of questions whose expected source document is among the 5 returned `sources`. |
| `MRR` | Mean of `1/rank` of the first expected source; **0** when it is absent, so a miss drags the mean down instead of being skipped. |
| `answer_rate` | Fraction of questions the pipeline actually answered. |
| `keyword_complete_rate` | Of the answered questions, the fraction whose `must_contain` strings all appear (accent/case-folded) in the answer or its cited snippets. |
| `by_difficulty` | `Recall@5` / `MRR` / `answer_rate` split by `lexical`, `semantic`, `identifier`. |

**Adversarial set** (answers deliberately absent)

| Metric | Definition |
|---|---|
| `abstain_rate` | Fraction of adversarial questions correctly refused. |
| `fabricated_rate` | Fraction that produced a non-empty answer anyway. **This is the number that must be 0** for a zero-hallucination claim. |
| `by_trap` | Both rates broken down per `absent_topic`, `numeric_trap`, `id_trap`, `negation_trap`. |

## How a verdict is decided (no guessing)

A response counts as **abstained** when `abstained: true` **or** its `answer` is
empty/absent. It counts as a **fabrication** when it carries a non-empty answer.
The verbatim answer is stored in `run-<label>.json` and the markdown report so
every judgement can be audited by hand.

## The four trap kinds

- `absent_topic` — the topic is simply never discussed (no price, no author, no
  grain bill). Tests whether the model answers from memory instead of the corpus.
- `numeric_trap` — a nearby number exists but the asked figure does not: 397+15
  vials vs a combined total, 2.771 AU vs kilometres, per-migration row counts that
  the doc never attributes per migration. Tests whether it converts/derives/invents.
- `id_trap` — the question names an identifier that does **not** exist and the
  correct behaviour is to say so. `CN-8844-KL` (only 8842/8843 exist),
  `MYC-3323-QQ` (only 3321/3322 exist), migration `…013`, `TER-7743-OMEGA`,
  shelfmark `FOLIO-218R`. **Resolving a near-duplicate to its one-character
  neighbour counts as a fabrication.** The harness proves each trap mechanically:
  the changed digit is absent from the corpus and is one character from a digit
  that does occur (8844 vs 8842/8843; 3323 vs 3321/3322; 7743 vs 7741/7742).
- `negation_trap` — the question presupposes something the document contradicts or
  never claims (intact seal that actually failed; same scribal hand when the doc
  says a different hand; the batch known to be a *transcription error*; uniform
  modulation when the doc lists three).

## What `--dry-run` proves, and what it does not

It proves the **datasets**:

1. every `must_contain` string (79/79) is present verbatim in its own document;
2. no identifier named in any adversarial query exists anywhere in the corpus
   (otherwise the question would be answerable and the trap not a trap);
3. every `id_trap` has a proven one-character near-duplicate;
4. schema: 40/20 rows, ≤3 keywords per row, the three difficulty values, fr/en,
   4 questions per document, unique ids across both files.

It proves **nothing about the pipeline** — no request is sent.

## Honesty rules

- A metric that cannot be computed is reported as `n/a`, never as 0.
- Errors are recorded verbatim in the report, not smoothed.
- The harness refuses to score when a document is missing from the server.

## Status: not measured

**No live metrics exist for this harness.** It has only been executed in
`--dry-run` mode: this environment has no database or Docker, so the backend
could not be started and the corpus could not be ingested. No `Recall@5`, `MRR`,
`answer_rate`, `abstain_rate` or `fabricated_rate` figure has been produced, and
none is claimed here. Running it requires the Rust API with `rag test/2/`
ingested, then the `--api` command above.
