# RAG retrieval evaluation — baseline

- API: `http://127.0.0.1:8000/api/v1/rag/search`
- Run started: 2026-11-06T16:54:42.271202+00:00  ·  finished: 2026-11-06T16:56:23.662800+00:00
- Questions: 28  ·  limit=10  ·  reps=1  ·  scopes=['module', 'global']
- Question bank SHA-256 (first 16 hex): `9612bfd5c9a26a77`

## Headline metrics

`module` = search filtered to the document's own module (the natural in-app search). `global` = no module filter, i.e. cross-document ranking.

| scope  | n  | Recall@1 | Recall@3 | Recall@5 | MRR    | tie rate | errors |
|--------|----|----------|----------|----------|--------|----------|--------|
| module | 28 | 0.0%     | 0.0%     | 0.0%     | n/a    | 0.0%     | 0      |
| global | 28 | 100.0%   | 100.0%   | 100.0%   | 1.0000 | 0.0%     | 0      |

## Score distribution / RRF collapse evidence

RRF constant k=60.0; a single ranking's first place contributes 1/(k+1) = **0.016393442623**.

| scope  | scores seen | scores == 1/(60+1) | share | queries with top hit == 1/(60+1) |
|--------|-------------|--------------------|-------|----------------------------------|
| module | 0           | 0                  | n/a   | 0/0                              |
| global | 280         | 27                 | 9.6%  | 27/28                            |

## Per-question results (rep 1)

| qid | expected document                     | module: rank | module: score | module: top hit | global: rank | global: score | global: top hit                       |
|-----|---------------------------------------|--------------|---------------|-----------------|--------------|---------------|---------------------------------------|
| 1   | 01-anatomie-cardiaque.md              | miss         | n/a           | ?               | 1            | 0.016393      | 01-anatomie-cardiaque.md              |
| 2   | 01-anatomie-cardiaque.md              | miss         | n/a           | ?               | 1            | 0.016393      | 01-anatomie-cardiaque.md              |
| 3   | 01-anatomie-cardiaque.md              | miss         | n/a           | ?               | 1            | 0.032787      | 01-anatomie-cardiaque.md              |
| 4   | 02-physiologie-respiratoire.md        | miss         | n/a           | ?               | 1            | 0.016393      | 02-physiologie-respiratoire.md        |
| 5   | 02-physiologie-respiratoire.md        | miss         | n/a           | ?               | 1            | 0.016393      | 02-physiologie-respiratoire.md        |
| 6   | 03-pharmacologie-antibiotiques.md     | miss         | n/a           | ?               | 1            | 0.016393      | 03-pharmacologie-antibiotiques.md     |
| 7   | 03-pharmacologie-antibiotiques.md     | miss         | n/a           | ?               | 1            | 0.016393      | 03-pharmacologie-antibiotiques.md     |
| 8   | 04-semiologie-neurologique.md         | miss         | n/a           | ?               | 1            | 0.016393      | 04-semiologie-neurologique.md         |
| 9   | 04-semiologie-neurologique.md         | miss         | n/a           | ?               | 1            | 0.016393      | 04-semiologie-neurologique.md         |
| 10  | 05-biochimie-hemoglobine.md           | miss         | n/a           | ?               | 1            | 0.016393      | 05-biochimie-hemoglobine.md           |
| 11  | 05-biochimie-hemoglobine.md           | miss         | n/a           | ?               | 1            | 0.016393      | 05-biochimie-hemoglobine.md           |
| 12  | 06-embryologie-developpement.md       | miss         | n/a           | ?               | 1            | 0.016393      | 06-embryologie-developpement.md       |
| 13  | 07-microbiologie-virus.md             | miss         | n/a           | ?               | 1            | 0.016393      | 07-microbiologie-virus.md             |
| 14  | 08-hematologie-coagulation.md         | miss         | n/a           | ?               | 1            | 0.016393      | 08-hematologie-coagulation.md         |
| 15  | 09-immunologie-systeme-immunitaire.md | miss         | n/a           | ?               | 1            | 0.016393      | 09-immunologie-systeme-immunitaire.md |
| 16  | 09-immunologie-systeme-immunitaire.md | miss         | n/a           | ?               | 1            | 0.016393      | 09-immunologie-systeme-immunitaire.md |
| 17  | 10-nutrition-metabolisme.md           | miss         | n/a           | ?               | 1            | 0.016393      | 10-nutrition-metabolisme.md           |
| 18  | 10-nutrition-metabolisme.md           | miss         | n/a           | ?               | 1            | 0.016393      | 10-nutrition-metabolisme.md           |
| 19  | 01-cryogenic-logistics.md             | miss         | n/a           | ?               | 1            | 0.016393      | 01-cryogenic-logistics.md             |
| 20  | 02-satellite-telemetry.md             | miss         | n/a           | ?               | 1            | 0.016393      | 02-satellite-telemetry.md             |
| 21  | 03-mycology-field-notes.md            | miss         | n/a           | ?               | 1            | 0.016393      | 03-mycology-field-notes.md            |
| 22  | 04-invented-lexicon.md                | miss         | n/a           | ?               | 1            | 0.016393      | 04-invented-lexicon.md                |
| 23  | 05-railway-timetable.md               | miss         | n/a           | ?               | 1            | 0.016393      | 05-railway-timetable.md               |
| 24  | 06-database-migrations.md             | miss         | n/a           | ?               | 1            | 0.016393      | 06-database-migrations.md             |
| 25  | 07-deep-sea-catalogue.md              | miss         | n/a           | ?               | 1            | 0.016393      | 07-deep-sea-catalogue.md              |
| 26  | 08-archival-manuscripts.md            | miss         | n/a           | ?               | 1            | 0.016393      | 08-archival-manuscripts.md            |
| 27  | 09-asteroid-tracking.md               | miss         | n/a           | ?               | 1            | 0.016393      | 09-asteroid-tracking.md               |
| 28  | 10-fermentation-batches.md            | miss         | n/a           | ?               | 1            | 0.016393      | 10-fermentation-batches.md            |

## Failures — expected document not ranked #1 (28 of 56 query-scopes)

| scope  | qid | expected                              | rank | returned #1 | score | query                                                                  |
|--------|-----|---------------------------------------|------|-------------|-------|------------------------------------------------------------------------|
| module | 1   | 01-anatomie-cardiaque.md              | miss | ?           | n/a   | Quelles sont les quatre cavités du cœur et l'épaisseur de la paroi du  |
| module | 2   | 01-anatomie-cardiaque.md              | miss | ?           | n/a   | Quel est le rôle du nœud sino-auriculaire et quelle est sa fréquence e |
| module | 3   | 01-anatomie-cardiaque.md              | miss | ?           | n/a   | D'où naissent les artères coronaires et que vascularise l'artère coron |
| module | 4   | 02-physiologie-respiratoire.md        | miss | ?           | n/a   | Quels sont les volumes et capacités pulmonaires de l'adulte en millili |
| module | 5   | 02-physiologie-respiratoire.md        | miss | ?           | n/a   | Sous quelles formes le dioxyde de carbone est-il transporté dans le sa |
| module | 6   | 03-pharmacologie-antibiotiques.md     | miss | ?           | n/a   | Quel est le mécanisme d'action des bêta-lactamines sur la paroi bactér |
| module | 7   | 03-pharmacologie-antibiotiques.md     | miss | ?           | n/a   | Sur quelles sous-unités ribosomiques agissent les aminoglycosides et l |
| module | 8   | 04-semiologie-neurologique.md         | miss | ?           | n/a   | Quelle est la différence clinique entre l'aphasie de Broca et l'aphasi |
| module | 9   | 04-semiologie-neurologique.md         | miss | ?           | n/a   | Que traduit le signe de Babinski et comment reconnaître une atteinte c |
| module | 10  | 05-biochimie-hemoglobine.md           | miss | ?           | n/a   | Quelle est la structure de l'hémoglobine et quelle est la valeur norma |
| module | 11  | 05-biochimie-hemoglobine.md           | miss | ?           | n/a   | Comment les anémies sont-elles classées selon le VGM ?                 |
| module | 12  | 06-embryologie-developpement.md       | miss | ?           | n/a   | Quand a lieu la nidation et quels sont les trois feuillets embryonnair |
| module | 13  | 07-microbiologie-virus.md             | miss | ?           | n/a   | Quelles sont les étapes du cycle de réplication virale ?               |
| module | 14  | 08-hematologie-coagulation.md         | miss | ?           | n/a   | Quel est le mécanisme d'action de la warfarine et des anticoagulants o |
| module | 15  | 09-immunologie-systeme-immunitaire.md | miss | ?           | n/a   | Quelles sont les cinq classes d'immunoglobulines et où trouve-t-on les |
| module | 16  | 09-immunologie-systeme-immunitaire.md | miss | ?           | n/a   | Quels sont les quatre types de réactions d'hypersensibilité ?          |
| module | 17  | 10-nutrition-metabolisme.md           | miss | ?           | n/a   | Combien de kcal apportent les glucides, les lipides et les protéines p |
| module | 18  | 10-nutrition-metabolisme.md           | miss | ?           | n/a   | Quel IMC définit l'obésité et quels sont les troubles nutritionnels dé |
| module | 19  | 01-cryogenic-logistics.md             | miss | ?           | n/a   | Which container's vacuum seal failed and how many vials went unaccount |
| module | 20  | 02-satellite-telemetry.md             | miss | ?           | n/a   | What is the downlink frequency of ORBITALIS-NEPTUNE-7B-DELTA-PRIME-884 |
| module | 21  | 03-mycology-field-notes.md            | miss | ?           | n/a   | What is the spore count per square centimetre for sample MYC-3321-QQ a |
| module | 22  | 04-invented-lexicon.md                | miss | ?           | n/a   | What does the invented word velocitraptorian mean and what is its lexi |
| module | 23  | 05-railway-timetable.md               | miss | ?           | n/a   | What time does TGV-8842-REGIONAL-EXPRESS depart and from which platfor |
| module | 24  | 06-database-migrations.md             | miss | ?           | n/a   | What did migration 20261104000009_rag_embedding_1024 change?           |
| module | 25  | 07-deep-sea-catalogue.md              | miss | ?           | n/a   | What is the body length of specimen DS-4472-BL and at what depth was i |
| module | 26  | 08-archival-manuscripts.md            | miss | ?           | n/a   | What is the cote of the Latin manuscript dated 1473 and how many folio |
| module | 27  | 09-asteroid-tracking.md               | miss | ?           | n/a   | What is the semi-major axis and period of asteroid 2026 QR-4472-OMEGA- |
| module | 28  | 10-fermentation-batches.md            | miss | ?           | n/a   | What final gravity and pH did batch BREW-8842-ABV-ULTRA-9903-OMEGA rea |

## Errors (0)

None — every request returned HTTP 200 with a JSON array.

## Document visibility sanity check

- `GET /api/v1/rag/documents` returned **20** documents (HTTP 200).
- All 20 expected documents are visible to this account.

## Authentication used

- Method: `register`  ·  email: `rag_eval_harness@example.com`  ·  role: `student`  ·  plan: `free`
- has_access: `False`  ·  access_status: `approved`  ·  accreditation_status: `approved`

## Raw per-question detail (rep 1, all scopes)

### q1 — `01-anatomie-cardiaque.md` (module `test`)

> Quelles sont les quatre cavités du cœur et l'épaisseur de la paroi du ventricule gauche ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 01-anatomie-cardiaque.md <-- EXPECTED
  2. `0.015625000000` 01-anatomie-cardiaque.md <-- EXPECTED
  3. `0.015151515152` 02-physiologie-respiratoire.md
  4. `0.014925373134` 06-embryologie-developpement.md
  5. `0.013698630137` 05-biochimie-hemoglobine.md
  6. `0.013513513514` 09-immunologie-systeme-immunitaire.md
  7. `0.013157894737` 08-hematologie-coagulation.md
  8. `0.012658227848` 02-physiologie-respiratoire.md
  9. `0.012345679012` 08-hematologie-coagulation.md
  10. `0.012195121951` 10-nutrition-metabolisme.md

### q2 — `01-anatomie-cardiaque.md` (module `test`)

> Quel est le rôle du nœud sino-auriculaire et quelle est sa fréquence en battements par minute ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 01-anatomie-cardiaque.md <-- EXPECTED
  2. `0.016129032258` 01-anatomie-cardiaque.md <-- EXPECTED
  3. `0.014925373134` 06-embryologie-developpement.md
  4. `0.014705882353` 02-physiologie-respiratoire.md
  5. `0.014084507042` 02-physiologie-respiratoire.md
  6. `0.013513513514` 08-hematologie-coagulation.md
  7. `0.013333333333` 08-hematologie-coagulation.md
  8. `0.013157894737` 05-biochimie-hemoglobine.md
  9. `0.012987012987` 09-immunologie-systeme-immunitaire.md
  10. `0.012345679012` 04-semiologie-neurologique.md

### q3 — `01-anatomie-cardiaque.md` (module `test`)

> D'où naissent les artères coronaires et que vascularise l'artère coronaire droite ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.032786885246` 01-anatomie-cardiaque.md <-- EXPECTED
  2. `0.016129032258` 01-anatomie-cardiaque.md <-- EXPECTED
  3. `0.014925373134` 02-physiologie-respiratoire.md
  4. `0.014705882353` 06-embryologie-developpement.md
  5. `0.013888888889` 02-physiologie-respiratoire.md
  6. `0.013698630137` 08-hematologie-coagulation.md
  7. `0.013333333333` 08-hematologie-coagulation.md
  8. `0.012820512821` 04-semiologie-neurologique.md
  9. `0.012658227848` 05-biochimie-hemoglobine.md
  10. `0.012195121951` 09-immunologie-systeme-immunitaire.md

### q4 — `02-physiologie-respiratoire.md` (module `test`)

> Quels sont les volumes et capacités pulmonaires de l'adulte en millilitres ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 02-physiologie-respiratoire.md <-- EXPECTED
  2. `0.015625000000` 01-anatomie-cardiaque.md
  3. `0.015151515152` 02-physiologie-respiratoire.md <-- EXPECTED
  4. `0.014705882353` 10-nutrition-metabolisme.md
  5. `0.014492753623` 05-biochimie-hemoglobine.md
  6. `0.014084507042` 05-biochimie-hemoglobine.md
  7. `0.013698630137` 01-anatomie-cardiaque.md
  8. `0.013333333333` 10-nutrition-metabolisme.md
  9. `0.012987012987` 08-hematologie-coagulation.md
  10. `0.012500000000` 07-microbiologie-virus.md

### q5 — `02-physiologie-respiratoire.md` (module `test`)

> Sous quelles formes le dioxyde de carbone est-il transporté dans le sang ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 02-physiologie-respiratoire.md <-- EXPECTED
  2. `0.016129032258` 02-physiologie-respiratoire.md <-- EXPECTED
  3. `0.015873015873` 05-biochimie-hemoglobine.md
  4. `0.014492753623` 05-biochimie-hemoglobine.md
  5. `0.014285714286` 01-anatomie-cardiaque.md
  6. `0.014084507042` 01-anatomie-cardiaque.md
  7. `0.013888888889` 08-hematologie-coagulation.md
  8. `0.013157894737` 08-hematologie-coagulation.md
  9. `0.012820512821` 09-immunologie-systeme-immunitaire.md
  10. `0.012048192771` 10-nutrition-metabolisme.md

### q6 — `03-pharmacologie-antibiotiques.md` (module `test`)

> Quel est le mécanisme d'action des bêta-lactamines sur la paroi bactérienne ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 03-pharmacologie-antibiotiques.md <-- EXPECTED
  2. `0.015384615385` 07-microbiologie-virus.md
  3. `0.015151515152` 09-immunologie-systeme-immunitaire.md
  4. `0.014285714286` 08-hematologie-coagulation.md
  5. `0.013888888889` 10-nutrition-metabolisme.md
  6. `0.013333333333` 05-biochimie-hemoglobine.md
  7. `0.013157894737` 01-anatomie-cardiaque.md
  8. `0.012987012987` 08-hematologie-coagulation.md
  9. `0.012820512821` 06-embryologie-developpement.md
  10. `0.012048192771` 09-immunologie-systeme-immunitaire.md

### q7 — `03-pharmacologie-antibiotiques.md` (module `test`)

> Sur quelles sous-unités ribosomiques agissent les aminoglycosides et les macrolides ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 03-pharmacologie-antibiotiques.md <-- EXPECTED
  2. `0.015384615385` 07-microbiologie-virus.md
  3. `0.014925373134` 10-nutrition-metabolisme.md
  4. `0.014705882353` 09-immunologie-systeme-immunitaire.md
  5. `0.014492753623` 05-biochimie-hemoglobine.md
  6. `0.013333333333` 02-physiologie-respiratoire.md
  7. `0.012820512821` 08-hematologie-coagulation.md
  8. `0.012345679012` 04-semiologie-neurologique.md
  9. `0.012048192771` 01-anatomie-cardiaque.md
  10. `0.011904761905` 06-embryologie-developpement.md

### q8 — `04-semiologie-neurologique.md` (module `test`)

> Quelle est la différence clinique entre l'aphasie de Broca et l'aphasie de Wernicke ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 04-semiologie-neurologique.md <-- EXPECTED
  2. `0.015384615385` 04-semiologie-neurologique.md <-- EXPECTED
  3. `0.015151515152` 09-immunologie-systeme-immunitaire.md
  4. `0.014925373134` 01-anatomie-cardiaque.md
  5. `0.014705882353` 08-hematologie-coagulation.md
  6. `0.014084507042` 07-microbiologie-virus.md
  7. `0.013888888889` 09-immunologie-systeme-immunitaire.md
  8. `0.013333333333` 01-anatomie-cardiaque.md
  9. `0.012658227848` 10-nutrition-metabolisme.md
  10. `0.012345679012` 03-pharmacologie-antibiotiques.md

### q9 — `04-semiologie-neurologique.md` (module `test`)

> Que traduit le signe de Babinski et comment reconnaître une atteinte centrale ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 04-semiologie-neurologique.md <-- EXPECTED
  2. `0.015384615385` 04-semiologie-neurologique.md <-- EXPECTED
  3. `0.015151515152` 06-embryologie-developpement.md
  4. `0.014925373134` 05-biochimie-hemoglobine.md
  5. `0.014705882353` 08-hematologie-coagulation.md
  6. `0.014084507042` 07-microbiologie-virus.md
  7. `0.013888888889` 01-anatomie-cardiaque.md
  8. `0.013698630137` 08-hematologie-coagulation.md
  9. `0.013513513514` 10-nutrition-metabolisme.md
  10. `0.013157894737` 05-biochimie-hemoglobine.md

### q10 — `05-biochimie-hemoglobine.md` (module `test`)

> Quelle est la structure de l'hémoglobine et quelle est la valeur normale de la P50 ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 05-biochimie-hemoglobine.md <-- EXPECTED
  2. `0.015625000000` 02-physiologie-respiratoire.md
  3. `0.015384615385` 05-biochimie-hemoglobine.md <-- EXPECTED
  4. `0.014925373134` 02-physiologie-respiratoire.md
  5. `0.014285714286` 08-hematologie-coagulation.md
  6. `0.013513513514` 08-hematologie-coagulation.md
  7. `0.013333333333` 01-anatomie-cardiaque.md
  8. `0.013157894737` 01-anatomie-cardiaque.md
  9. `0.012500000000` 10-nutrition-metabolisme.md
  10. `0.011904761905` 06-embryologie-developpement.md

### q11 — `05-biochimie-hemoglobine.md` (module `test`)

> Comment les anémies sont-elles classées selon le VGM ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 05-biochimie-hemoglobine.md <-- EXPECTED
  2. `0.016129032258` 05-biochimie-hemoglobine.md <-- EXPECTED
  3. `0.015151515152` 08-hematologie-coagulation.md
  4. `0.014492753623` 08-hematologie-coagulation.md
  5. `0.014285714286` 10-nutrition-metabolisme.md
  6. `0.014084507042` 07-microbiologie-virus.md
  7. `0.013888888889` 09-immunologie-systeme-immunitaire.md
  8. `0.013513513514` 10-nutrition-metabolisme.md
  9. `0.013333333333` 02-physiologie-respiratoire.md
  10. `0.012195121951` 09-immunologie-systeme-immunitaire.md

### q12 — `06-embryologie-developpement.md` (module `test`)

> Quand a lieu la nidation et quels sont les trois feuillets embryonnaires de la gastrulation ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 06-embryologie-developpement.md <-- EXPECTED
  2. `0.015384615385` 06-embryologie-developpement.md <-- EXPECTED
  3. `0.015151515152` 01-anatomie-cardiaque.md
  4. `0.014925373134` 01-anatomie-cardiaque.md
  5. `0.014492753623` 07-microbiologie-virus.md
  6. `0.014285714286` 02-physiologie-respiratoire.md
  7. `0.013888888889` 05-biochimie-hemoglobine.md
  8. `0.013698630137` 08-hematologie-coagulation.md
  9. `0.013513513514` 09-immunologie-systeme-immunitaire.md
  10. `0.013157894737` 04-semiologie-neurologique.md

### q13 — `07-microbiologie-virus.md` (module `test`)

> Quelles sont les étapes du cycle de réplication virale ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 07-microbiologie-virus.md <-- EXPECTED
  2. `0.015384615385` 07-microbiologie-virus.md <-- EXPECTED
  3. `0.015151515152` 06-embryologie-developpement.md
  4. `0.014925373134` 09-immunologie-systeme-immunitaire.md
  5. `0.014705882353` 03-pharmacologie-antibiotiques.md
  6. `0.014084507042` 09-immunologie-systeme-immunitaire.md
  7. `0.013888888889` 08-hematologie-coagulation.md
  8. `0.013157894737` 05-biochimie-hemoglobine.md
  9. `0.012820512821` 08-hematologie-coagulation.md
  10. `0.012500000000` 04-semiologie-neurologique.md

### q14 — `08-hematologie-coagulation.md` (module `test`)

> Quel est le mécanisme d'action de la warfarine et des anticoagulants oraux directs ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 08-hematologie-coagulation.md <-- EXPECTED
  2. `0.016129032258` 08-hematologie-coagulation.md <-- EXPECTED
  3. `0.015151515152` 03-pharmacologie-antibiotiques.md
  4. `0.014925373134` 09-immunologie-systeme-immunitaire.md
  5. `0.014705882353` 07-microbiologie-virus.md
  6. `0.014492753623` 01-anatomie-cardiaque.md
  7. `0.013333333333` 01-anatomie-cardiaque.md
  8. `0.013157894737` 05-biochimie-hemoglobine.md
  9. `0.012500000000` 05-biochimie-hemoglobine.md
  10. `0.012345679012` 10-nutrition-metabolisme.md

### q15 — `09-immunologie-systeme-immunitaire.md` (module `test`)

> Quelles sont les cinq classes d'immunoglobulines et où trouve-t-on les IgA ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 09-immunologie-systeme-immunitaire.md <-- EXPECTED
  2. `0.015625000000` 05-biochimie-hemoglobine.md
  3. `0.015384615385` 09-immunologie-systeme-immunitaire.md <-- EXPECTED
  4. `0.014925373134` 07-microbiologie-virus.md
  5. `0.014705882353` 10-nutrition-metabolisme.md
  6. `0.014084507042` 03-pharmacologie-antibiotiques.md
  7. `0.013513513514` 08-hematologie-coagulation.md
  8. `0.012987012987` 08-hematologie-coagulation.md
  9. `0.012500000000` 01-anatomie-cardiaque.md
  10. `0.012345679012` 05-biochimie-hemoglobine.md

### q16 — `09-immunologie-systeme-immunitaire.md` (module `test`)

> Quels sont les quatre types de réactions d'hypersensibilité ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 09-immunologie-systeme-immunitaire.md <-- EXPECTED
  2. `0.015384615385` 09-immunologie-systeme-immunitaire.md <-- EXPECTED
  3. `0.015151515152` 07-microbiologie-virus.md
  4. `0.014925373134` 03-pharmacologie-antibiotiques.md
  5. `0.014492753623` 05-biochimie-hemoglobine.md
  6. `0.014285714286` 08-hematologie-coagulation.md
  7. `0.014084507042` 10-nutrition-metabolisme.md
  8. `0.013888888889` 08-hematologie-coagulation.md
  9. `0.013333333333` 01-anatomie-cardiaque.md
  10. `0.012345679012` 04-semiologie-neurologique.md

### q17 — `10-nutrition-metabolisme.md` (module `test`)

> Combien de kcal apportent les glucides, les lipides et les protéines par gramme ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 10-nutrition-metabolisme.md <-- EXPECTED
  2. `0.015873015873` 10-nutrition-metabolisme.md <-- EXPECTED
  3. `0.015151515152` 05-biochimie-hemoglobine.md
  4. `0.014925373134` 05-biochimie-hemoglobine.md
  5. `0.014705882353` 03-pharmacologie-antibiotiques.md
  6. `0.014492753623` 09-immunologie-systeme-immunitaire.md
  7. `0.014285714286` 07-microbiologie-virus.md
  8. `0.014084507042` 02-physiologie-respiratoire.md
  9. `0.012658227848` 08-hematologie-coagulation.md
  10. `0.012500000000` 04-semiologie-neurologique.md

### q18 — `10-nutrition-metabolisme.md` (module `test`)

> Quel IMC définit l'obésité et quels sont les troubles nutritionnels décrits ?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 10-nutrition-metabolisme.md <-- EXPECTED
  2. `0.015625000000` 10-nutrition-metabolisme.md <-- EXPECTED
  3. `0.014925373134` 05-biochimie-hemoglobine.md
  4. `0.014705882353` 05-biochimie-hemoglobine.md
  5. `0.014084507042` 09-immunologie-systeme-immunitaire.md
  6. `0.013888888889` 04-semiologie-neurologique.md
  7. `0.013698630137` 07-microbiologie-virus.md
  8. `0.013157894737` 09-immunologie-systeme-immunitaire.md
  9. `0.012987012987` 08-hematologie-coagulation.md
  10. `0.012658227848` 06-embryologie-developpement.md

### q19 — `01-cryogenic-logistics.md` (module `random`)

> Which container's vacuum seal failed and how many vials went unaccounted for?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 01-cryogenic-logistics.md <-- EXPECTED
  2. `0.015384615385` 02-satellite-telemetry.md
  3. `0.015151515152` 03-mycology-field-notes.md
  4. `0.014705882353` 07-microbiologie-virus.md
  5. `0.014285714286` 09-immunologie-systeme-immunitaire.md
  6. `0.013698630137` 08-hematologie-coagulation.md
  7. `0.013513513514` 08-hematologie-coagulation.md
  8. `0.013333333333` 09-immunologie-systeme-immunitaire.md
  9. `0.013157894737` 09-asteroid-tracking.md
  10. `0.012987012987` 10-fermentation-batches.md

### q20 — `02-satellite-telemetry.md` (module `random`)

> What is the downlink frequency of ORBITALIS-NEPTUNE-7B-DELTA-PRIME-8842?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 02-satellite-telemetry.md <-- EXPECTED
  2. `0.015625000000` 09-asteroid-tracking.md
  3. `0.015151515152` 07-deep-sea-catalogue.md
  4. `0.014705882353` 01-cryogenic-logistics.md
  5. `0.013888888889` 04-semiologie-neurologique.md
  6. `0.013513513514` 06-embryologie-developpement.md
  7. `0.013333333333` 01-anatomie-cardiaque.md
  8. `0.013157894737` 03-pharmacologie-antibiotiques.md
  9. `0.012987012987` 02-physiologie-respiratoire.md
  10. `0.012820512821` 05-railway-timetable.md

### q21 — `03-mycology-field-notes.md` (module `random`)

> What is the spore count per square centimetre for sample MYC-3321-QQ and which species is it?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 03-mycology-field-notes.md <-- EXPECTED
  2. `0.015625000000` 07-deep-sea-catalogue.md
  3. `0.015384615385` 10-fermentation-batches.md
  4. `0.015151515152` 01-cryogenic-logistics.md
  5. `0.014084507042` 03-pharmacologie-antibiotiques.md
  6. `0.013513513514` 04-invented-lexicon.md
  7. `0.012987012987` 07-microbiologie-virus.md
  8. `0.012658227848` 02-satellite-telemetry.md
  9. `0.012500000000` 08-archival-manuscripts.md
  10. `0.012195121951` 09-asteroid-tracking.md

### q22 — `04-invented-lexicon.md` (module `random`)

> What does the invented word velocitraptorian mean and what is its lexical identifier?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 04-invented-lexicon.md <-- EXPECTED
  2. `0.015625000000` 03-mycology-field-notes.md
  3. `0.015151515152` 08-archival-manuscripts.md
  4. `0.014705882353` 07-deep-sea-catalogue.md
  5. `0.014084507042` 07-microbiologie-virus.md
  6. `0.013698630137` 06-embryologie-developpement.md
  7. `0.013333333333` 01-cryogenic-logistics.md
  8. `0.013157894737` 04-semiologie-neurologique.md
  9. `0.012987012987` 09-asteroid-tracking.md
  10. `0.012820512821` 03-pharmacologie-antibiotiques.md

### q23 — `05-railway-timetable.md` (module `random`)

> What time does TGV-8842-REGIONAL-EXPRESS depart and from which platform?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 05-railway-timetable.md <-- EXPECTED
  2. `0.015625000000` 02-physiologie-respiratoire.md
  3. `0.014925373134` 01-anatomie-cardiaque.md
  4. `0.014492753623` 08-archival-manuscripts.md
  5. `0.014285714286` 02-satellite-telemetry.md
  6. `0.014084507042` 01-cryogenic-logistics.md
  7. `0.013888888889` 04-invented-lexicon.md
  8. `0.013698630137` 08-hematologie-coagulation.md
  9. `0.013333333333` 06-embryologie-developpement.md
  10. `0.013157894737` 04-semiologie-neurologique.md

### q24 — `06-database-migrations.md` (module `random`)

> What did migration 20261104000009_rag_embedding_1024 change?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 06-database-migrations.md <-- EXPECTED
  2. `0.015625000000` 06-embryologie-developpement.md
  3. `0.015384615385` 01-cryogenic-logistics.md
  4. `0.015151515152` 03-mycology-field-notes.md
  5. `0.014925373134` 09-immunologie-systeme-immunitaire.md
  6. `0.014492753623` 07-microbiologie-virus.md
  7. `0.013888888889` 09-asteroid-tracking.md
  8. `0.013157894737` 10-fermentation-batches.md
  9. `0.012987012987` 08-hematologie-coagulation.md
  10. `0.012345679012` 10-nutrition-metabolisme.md

### q25 — `07-deep-sea-catalogue.md` (module `random`)

> What is the body length of specimen DS-4472-BL and at what depth was it collected?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 07-deep-sea-catalogue.md <-- EXPECTED
  2. `0.015625000000` 03-mycology-field-notes.md
  3. `0.015151515152` 09-asteroid-tracking.md
  4. `0.014285714286` 01-cryogenic-logistics.md
  5. `0.014084507042` 04-invented-lexicon.md
  6. `0.013888888889` 08-archival-manuscripts.md
  7. `0.013698630137` 02-satellite-telemetry.md
  8. `0.013513513514` 01-anatomie-cardiaque.md
  9. `0.013157894737` 06-embryologie-developpement.md
  10. `0.012345679012` 10-fermentation-batches.md

### q26 — `08-archival-manuscripts.md` (module `random`)

> What is the cote of the Latin manuscript dated 1473 and how many folios does it have?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 08-archival-manuscripts.md <-- EXPECTED
  2. `0.015625000000` 03-mycology-field-notes.md
  3. `0.015384615385` 07-deep-sea-catalogue.md
  4. `0.015151515152` 06-embryologie-developpement.md
  5. `0.014492753623` 01-anatomie-cardiaque.md
  6. `0.014285714286` 04-semiologie-neurologique.md
  7. `0.014084507042` 01-cryogenic-logistics.md
  8. `0.013698630137` 07-microbiologie-virus.md
  9. `0.013513513514` 09-asteroid-tracking.md
  10. `0.013333333333` 04-invented-lexicon.md

### q27 — `09-asteroid-tracking.md` (module `random`)

> What is the semi-major axis and period of asteroid 2026 QR-4472-OMEGA-PRIME-8842?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 09-asteroid-tracking.md <-- EXPECTED
  2. `0.015625000000` 02-satellite-telemetry.md
  3. `0.015151515152` 07-deep-sea-catalogue.md
  4. `0.014492753623` 04-invented-lexicon.md
  5. `0.014285714286` 03-mycology-field-notes.md
  6. `0.014084507042` 10-fermentation-batches.md
  7. `0.013888888889` 01-cryogenic-logistics.md
  8. `0.012345679012` 05-railway-timetable.md
  9. `0.011904761905` 08-archival-manuscripts.md
  10. `0.011764705882` 06-embryologie-developpement.md

### q28 — `10-fermentation-batches.md` (module `random`)

> What final gravity and pH did batch BREW-8842-ABV-ULTRA-9903-OMEGA reach?

- **module**: returned an empty list
- **global** — expected doc at rank 1 (10 hits, 10 distinct scores):
  1. `0.016393442623` 10-fermentation-batches.md <-- EXPECTED
  2. `0.015625000000` 01-cryogenic-logistics.md
  3. `0.015151515152` 07-deep-sea-catalogue.md
  4. `0.014925373134` 03-mycology-field-notes.md
  5. `0.013888888889` 09-asteroid-tracking.md
  6. `0.013698630137` 10-nutrition-metabolisme.md
  7. `0.013333333333` 04-invented-lexicon.md
  8. `0.013157894737` 02-satellite-telemetry.md
  9. `0.012500000000` 08-archival-manuscripts.md
  10. `0.012345679012` 06-embryologie-developpement.md
