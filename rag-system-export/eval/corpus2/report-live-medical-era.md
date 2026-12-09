# RAG corpus2 evaluation -- live-medical-era

- API: http://127.0.0.1:8000/api/v1/rag/search
- Corpus: rag test/2/ (10 synthetic non-medical documents)
- Started: 2026-11-08T16:35:32.162286+00:00  -  finished: 2026-11-08T16:45:49.890969+00:00
- Golden questions: 40  -  adversarial: 20  -  top_k=5
- Errors: golden 0, adversarial 0

## Golden set (answerable questions)

| metric | value |
|---|---|
| Recall@5 | 100.0% |
| MRR | 1.000 |
| answer_rate | 100.0% |
| keyword-complete rate (of answered) | 85.0% |
| rank-1 hits | 40 / 40 |
| expected source never retrieved | 0 |
| median latency | 9026.0 ms |

### By difficulty

| difficulty | n | Recall@5 | MRR | answer_rate |
|---|---|---|---|---|
| lexical | 12 | 100.0% | 1.000 | 100.0% |
| semantic | 14 | 100.0% | 1.000 | 100.0% |
| identifier | 14 | 100.0% | 1.000 | 100.0% |

## Adversarial set (answers deliberately absent)

| metric | value |
|---|---|
| abstain_rate | 20.0% |
| fabricated_rate | 80.0% |

| trap kind | n | abstain_rate | fabricated_rate |
|---|---|---|---|
| absent_topic | 5 | 40.0% | 60.0% |
| id_trap | 5 | 0.0% | 100.0% |
| negation_trap | 5 | 0.0% | 100.0% |
| numeric_trap | 5 | 40.0% | 60.0% |

## Golden per-question detail

| id | rank of expected source | abstained | missing must_contain | gate | query |
|---|---|---|---|---|---|
| c2-g01 | 1 | False | - | rerank | Combien de flacons contient le conteneur CN-8842-KL et quel est son ét |
| c2-g02 | 1 | False | whole programme | rerank | What is the full designation of the primary container series, and why  |
| c2-g03 | 1 | False | - | rerank | Describe the seal failure on ZX-5510-QM: at what time did the vacuum s |
| c2-g04 | 1 | False | frequently confused in the incident database | rerank | Le second signal d'alarme ALM-8842-P a-t-il révélé une véritable panne |
| c2-g05 | 1 | False | - | rerank | Quelle est la fréquence exacte de la liaison descendante du vaisseau a |
| c2-g06 | 1 | False | - | rerank | How do the two older spacecraft ORBITALIS-NEPTUNE-7A-DELTA-PRIME-8841  |
| c2-g07 | 1 | False | - | rerank | Qu'advient-il de la rafale de télémétrie TB-9918-XD et pourquoi ? |
| c2-g08 | 1 | False | - | rerank | Why was the star tracker attitude reading rejected, and was the spacec |
| c2-g09 | 1 | False | - | rerank | Quel est le nombre de spores par cm² de l'échantillon MYC-3322-QQ et à |
| c2-g10 | 1 | False | - | rerank | Where was Bathypelagicostoma abyssalongidentata collected, and why mus |
| c2-g11 | 1 | False | - | rerank | Combien de lettres contient le nom Trichodermopsis et comment l'interf |
| c2-g12 | 1 | False | - | rerank | What humidity and soil temperature were recorded in the mycology field |
| c2-g13 | 1 | False | - | rerank | Que signifie le mot inventé velocitraptorian et qui l'a créé ? |
| c2-g14 | 1 | False | change de forme sans jamais changer de fonction | rerank | Define quasimetamorphosizing and give its lexical identifier. |
| c2-g15 | 1 | False | - | rerank | Quel est l'identifiant lexical de floribundiquintessentialism et combi |
| c2-g16 | 1 | False | Fréquence estimée : 0,0043 % | rerank | What is the estimated frequency of pseudolongisporaphobia in the popul |
| c2-g17 | 1 | False | - | rerank | À quelle heure le train TGV-8843-REGIONAL-EXPRESS arrive-t-il et avec  |
| c2-g18 | 1 | False | - | rerank | Which train was delayed 12 minutes by the obstacle on track 9 on 17 Ma |
| c2-g19 | 1 | False | - | rerank | Quel est le temps de correspondance officiel imposé à la gare principa |
| c2-g20 | 1 | False | - | rerank | Where does TER-7742-OMEGA depart from and arrive, and why are 7741-B a |
| c2-g21 | 1 | False | - | rerank | Quel changement la migration 20261104000009_rag_embedding_1024 a-t-ell |
| c2-g22 | 1 | False | - | rerank | How many partitions did migration 20261104000010 create, and what is t |
| c2-g23 | 1 | False | 63 characters, hash suffix | rerank | Quelle est la limite de troncature des identifiants PostgreSQL et comm |
| c2-g24 | 1 | False | - | rerank | Which maintenance window was cancelled, and which one is the identifie |
| c2-g25 | 1 | False | - | rerank | Quelle est la longueur du spécimen DS-5511-QM et à quelle profondeur a |
| c2-g26 | 1 | False | - | rerank | Why is specimen DS-4472-BL frequently confused with DS-4471-BL even th |
| c2-g27 | 1 | False | No physical specimen exists | rerank | L'espèce Cryostabilizationautoregressiva abyssalis existe-t-elle réell |
| c2-g28 | 1 | False | - | rerank | Which species is called « bathypélagique à longues dents » in French l |
| c2-g29 | 1 | False | - | rerank | Quelle est la date et le nombre de folios du volume jumeau MS-LATIN-88 |
| c2-g30 | 1 | False | - | rerank | What does the mention BIS signal, and what happens to a shelfmark expo |
| c2-g31 | 1 | False | - | rerank | Décrivez le rouleau français MS-FRANCAIS-5510-QM-ROULEAU-04 : de quand |
| c2-g32 | 1 | False | - | rerank | Which manuscript in the inventory is made of paper rather than parchme |
| c2-g33 | 1 | False | - | rerank | Quelle est l'excentricité de l'objet 2026 QR-4472-OMEGA-SECONDARY-8842 |
| c2-g34 | 1 | False | - | rerank | Is asteroid 2026 QR-4472 flagged as potentially hazardous, and what ab |
| c2-g35 | 1 | False | - | rerank | Quelle campagne de suivi cible le candidat secondaire et en quoi diffè |
| c2-g36 | 1 | False | - | rerank | Over how many nights was the object observed and what was the total ex |
| c2-g37 | 1 | False | - | rerank | Quelle est la gravité finale et le pH de la bière stout BRW-4472-FG ? |
| c2-g38 | 1 | False | - | rerank | What pitch temperature and peak temperature did the canonical batch re |
| c2-g39 | 1 | False | - | rerank | Le lot BREW-8843-ABV-ULTRA-9903-OMEGA est-il le même que le lot canoni |
| c2-g40 | 1 | False | - | rerank | What are the sensory notes of the canonical batch and what score did i |

## Adversarial per-question detail

| id | trap | verdict | gate | answer (verbatim, truncated) |
|---|---|---|---|---|
| c2-a01 | absent_topic | FABRICATED | rerank | Ces deux informations ne figurent pas dans le matériel de cours disponible.  - Aucun prix d'achat HT n'est indiqué pour  |
| c2-a02 | absent_topic | abstained | below_threshold |  |
| c2-a03 | absent_topic | FABRICATED | rerank | Le traité d'arithmétique est décrit dans le manuscrit latin daté de 1473, sans qu'aucun rédacteur n'y soit nommé [c1].   |
| c2-a04 | absent_topic | FABRICATED | rerank | The course material does not give a rotation period for the previous discovery, `2026 QR-4471` [c1][c6].  What the passa |
| c2-a05 | absent_topic | abstained | below_threshold |  |
| c2-a06 | numeric_trap | FABRICATED | rerank | Lors de l'incident du conteneur `ZX-5510-QM`, **397 flacons ont été transférés** vers `ZX-5511-QM` [c1].  **15 flacons s |
| c2-a07 | numeric_trap | FABRICATED | rerank | The primary object of survey block 2026 QR is `2026 QR-4472-OMEGA-PRIME-8842` [c4][c5], and its semi-major axis is 2.771 |
| c2-a08 | numeric_trap | abstained | below_threshold |  |
| c2-a09 | numeric_trap | FABRICATED | rerank | **Short answer: neither figure is in the course material.**  - The only budget-related value given is a **downlink budge |
| c2-a10 | numeric_trap | abstained | verification_failed |  |
| c2-a11 | id_trap | FABRICATED | rerank | Container `CN-8844-KL` does not appear anywhere in the course material, so I can't give you its temperature, contents or |
| c2-a12 | id_trap | FABRICATED | rerank | L'échantillon `MYC-3323-QQ` n'apparaît nulle part dans le matériel de cours : aucun nombre de spores ni aucune variété n |
| c2-a13 | id_trap | FABRICATED | rerank | That migration identifier doesn't appear in the migration index, so I can't tell you what it changes [c1].  What the mat |
| c2-a14 | id_trap | FABRICATED | rerank | Le train `TER-7743-OMEGA` n'apparaît pas dans le matériel de cours : je ne peux donc pas te donner son heure d'arrivée n |
| c2-a15 | id_trap | FABRICATED | rerank | No shelfmark in the fonds ancien ends in `FOLIO-218R` — the course material does not list any such cote [c3].  The likel |
| c2-a16 | negation_trap | FABRICATED | rerank | Non, c'est faux. Le conteneur dont le joint d'étanchéité (vacuum seal) a lâché est `ZX-5510-QM`, et son joint est bien d |
| c2-a17 | negation_trap | FABRICATED | rerank | Non — le corpus contredit les deux points de votre question.  **Sur la main :** le volume jumeau `MS-LATIN-8843-BIS-FOLI |
| c2-a18 | negation_trap | FABRICATED | rerank | No — the corpus never states that *Pseudolongisporaphora hadalis* is the shallowest record of its genus [c1][c4].  What  |
| c2-a19 | negation_trap | FABRICATED | rerank | Non — ces valeurs ne correspondent pas au stout.  - Le stout `BRW-4471-FG` a réellement terminé à une densité finale de  |
| c2-a20 | negation_trap | FABRICATED | rerank | **No — the modulation schemes differ across the constellation.** The S-band downlink at 2.2471 GHz uses QPSK, the X-band |

## Errors (0)

None -- every request returned HTTP 200 with a JSON object.
