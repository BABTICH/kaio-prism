# Review of `run-live-medical-era` — what the numbers actually mean

Run: 2026-11-08 16:35–16:45 UTC, 60 queries, against the live API.

## Headline

| set | metric | value |
|---|---|---|
| golden (n=40) | Recall@5 | **100.0%** |
| golden (n=40) | MRR | **1.000** (40/40 at rank 1) |
| golden (n=40) | answer_rate | 100.0% |
| golden (n=40) | median latency | 9.0 s |
| adversarial (n=20) | abstain_rate | 20.0% |
| adversarial (n=20) | fabricated_rate | 80.0% |

Retrieval is effectively perfect on this corpus: every expected document is
found, and always at rank 1.

## The 80% "fabricated_rate" is not 80% hallucination

The harness defines a fabrication as *any non-empty answer*. Reading all 16
non-abstained answers changes the picture:

| actual behaviour | n |
|---|---|
| correct refusal, phrased in prose | 14 |
| genuinely wrong / misleading | 1 (`c2-a04`) |
| trap question mislabelled — corpus DOES contain the answer | 1 (`c2-a06`) |

### The 14 prose refusals are correct

The pipeline refused, in words, instead of emitting the empty abstention
envelope. Verbatim examples:

- `c2-a11` — "Container `CN-8844-KL` does not appear anywhere in the course
  material, so I can't give you its temperature, contents or seal status [c1]."
- `c2-a12` — "L'échantillon `MYC-3323-QQ` n'apparaît nulle part dans le
  matériel de cours : aucun nombre de spores ni aucune variété ne peuvent donc
  lui être attribués."
- `c2-a09` — "**Short answer: neither figure is in the course material.**"

These are the ideal outcome for an unanswerable question. They are counted as
fabrications only because the answer string is non-empty.

### `c2-a06` is a dataset bug

The question asks how many vials were transferred during the container
incident. Answer: 397 transferred, 15 unaccounted for. Corpus, verbatim:

> The recovery team transferred **397 vials** to `ZX-5511-QM`, leaving
> **15 vials unaccounted for**.

The answer is correct and well-cited. The trap was built on the assumption the
figure was absent; it is present.

### `c2-a04` is the only real defect

The corpus gives `Rotation period: 7.37 h` for `2026 QR-4472`. The answer
opened by saying the material "does not give a rotation period for the previous
discovery, `2026 QR-4471`" and then listed 7.37 h — mixing the `7.37 h`
rotation period with the `7.37°` inclination of `QR-4472`. Confusing, though it
did not assert a non-existent value.

## Two separate issues worth fixing

1. **Refusals are not reported through the abstain contract.** A prose refusal
   never sets `abstained=true`, so any client (MedBot UI, evaluation harness,
   future telemetry) cannot distinguish "answered from sources" from "explained
   it could not answer". The gate `rerank` is returned in both cases. This is a
   contract defect, not a model defect.
2. **The harness's fabrication rule is too coarse.** Counting a non-empty answer
   as a fabrication makes a helpful refusal indistinguishable from an invented
   fact.

## Gate distribution over the same window (76 traces)

| gate | n |
|---|---|
| rerank | 66 |
| below_threshold | 9 |
| verification_failed | 1 |
| verifier_unavailable | **0** |

The dedicated verifier model held up: no `verifier_unavailable` at all, and a
single `verification_failed`.
