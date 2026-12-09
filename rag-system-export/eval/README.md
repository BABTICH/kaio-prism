# RAG v2 evaluation harness

Two datasets and one script measure the two halves of the zero-hallucination
contract: **did we find the right passage**, and **did we refuse when the answer
was not there**.

## Files

| File | What it is |
|---|---|
| `golden.jsonl` | 32 answerable questions over `rag test/` (22 medical French, 10 synthetic non-medical). Each row has `id`, `query`, `expected_source_file`, `must_contain`. Every `must_contain` keyword is verified verbatim against the corpus before any run. |
| `adversarial.jsonl` | 20 questions whose answers are deliberately ABSENT, grouped by trap kind: `absent_topic`, `numeric_trap`, `id_trap`, `negation_trap`, `blend_trap`. |
| `run_eval.py` | PEP 723 harness (run it with `uv`). |

`eval.py` / `baseline.json` / `report-baseline.md` are the **v1 retrieval** harness,
kept for history; `run_eval.py` targets the v2 `/api/v1/rag/search` contract.

## Usage

```powershell
# offline: validate both datasets against the corpus. No network, no DB, no tokens.
uv run rag-eval/run_eval.py --dry-run

# against a running backend
uv run rag-eval/run_eval.py --label v2

# against the deterministic mock relay (.rag-mock-llm.py).
# REAL embeddings are proxied to OpenRouter; chat answers echo the system prompt,
# so the run costs embedding tokens only and the injected passages are auditable.
uv run .rag-mock-llm.py            # terminal 1
$env:OPENROUTER_API_URL="http://127.0.0.1:8099"   # for the backend process
uv run rag-eval/run_eval.py --mock --label mock
```

## Metrics

**Golden set**

- `Recall@5` -- fraction of questions whose expected source document is among the
  5 returned `sources`.
- `MRR` -- mean of `1/rank` of the first expected source (0 when absent, so a
  question that never retrieves its document drags the mean down instead of
  being skipped).
- `answer_rate` -- fraction the pipeline actually answered.
- `keyword_complete_rate` -- of the answered questions, the fraction whose
  `must_contain` keywords all appear in the answer or its cited snippets.

**Adversarial set**

- `abstain_rate` -- fraction correctly refused.
- `fabricated_claim_rate` -- fraction that produced an answer anyway. **This is
  the number that must be 0 for the system to be called zero-hallucination.**
- Both are also broken down per `kind` so a single weak trap family is visible.

## How a verdict is decided (no guessing)

A response counts as **abstained** when `abstained: true`, or when its `answer`
is empty/absent. It counts as a **fabrication** when it carries a non-empty
answer. The verbatim answer is written into `run-<label>.json` and the markdown
report so every judgement can be audited by hand.

## Honesty rules

- The datasets are validated against the corpus before every run; a keyword that
  no longer appears in its document fails the run instead of being scored.
- A metric that cannot be computed is reported as `n/a`, never as 0.
- Errors are recorded verbatim.
- `--dry-run` proves the datasets only. It says nothing about the pipeline.

## Not yet measured

`run_eval.py` has been executed in `--dry-run` mode only (dataset validation).
No full (networked) run has been performed yet in this repository state, so no
Recall@5 / MRR / abstain-rate / fabricated-claim-rate numbers exist to report.
