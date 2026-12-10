# Handoff: Kaio Prism consolidation

Working directory: `d:\project\prism rag`

## Original request (from user)
- `d:\project\prism rag\rag-system-export` (Medosa RAG v2, Rust) is the **final version**.
- Update the RAG webpage:
  - Repo: https://github.com/BABTICH/kaio-prism.git
  - Live: https://kaio-prism-babtich.vercel.app/ (link it with the repo on Vercel)
- Update the link in the landing page for `medosa.app`. `kioken` is the same.
- Update the cards of these 2 (medosa.app and kioken): take screenshots of the real pages and use them. Also update the repo link.
- Archive the 2 old implementations (Python and Go).
- Make 2 new copies of the final version, one in Python and one in Go.
- Use the "hydrogen" subagent for fast work.

## Interview answers (given by the user)
| Question | Answer |
|---|---|
| Purpose | All: showcase/reference, production, exploration |
| Locations | Let the team locate files in `d:\project\prism rag`; clone kaio-prism repo as needed |
| Archive method | Move old versions into an archive folder inside `d:\project\prism rag` |
| Python/Go copies scope | Team decides (suggested default: full feature parity: HTTP API, ingestion, hybrid retrieval, rerank, abstain gate, cited generation, claim verification, repair loop, DB/R2) |
| Git | Commit and push if credentials exist, otherwise local commits only |
| Restrictions | None |
| Extra tests | Team decides; use existing `eval/` harness, `mock_llm_relay.py`, `test-corpora/` |

## Task prompt
### R1. Archive
Keep `rag-system-export` intact and unmodified. Move the 2 older Python and Go implementations into an archive folder inside `d:\project\prism rag`.

### R2. New Python and Go copies
Create new Python and Go versions of the final Rust system inside `d:\project\prism rag`. Structure and scope chosen by the team.

### R3. Webpage and landing
- Find the webpage and landing files locally, or clone `https://github.com/BABTICH/kaio-prism.git`.
- Update the webpage for RAG v2 and link it with https://kaio-prism-babtich.vercel.app/.
- Keep `medosa.app` and `kioken` links working.
- Capture screenshots of the real `medosa.app` and `kioken` pages and use them in the 2 cards.
- Update repository links.

### R4. Git
Commit and push to `https://github.com/BABTICH/kaio-prism.git` if credentials are available, otherwise prepare clean local commits.

## Verification resources
- `rag-system-export/eval/` (`run_eval.py`, `mock_llm_relay.py`, `corpus2/run_corpus2.py`)
- `rag-system-export/test-corpora/`

## Status (executed)
- `rag-system-export` is unchanged. It is committed as the reference.
- Old Python tree moved to `archive/python-v1/`. Old Go scaffold moved to `archive/go-v1/`. Legacy docs and old studio files moved with the Python archive.
- New Python port at `prism_py/`: FastAPI, ingestion, hybrid retrieval with RRF, rerank, gate, cited generation, independent verification, repair, in-memory and Postgres stores, R2/local object store. 49 tests pass.
- New Go port at `prism_go/`: `net/http` API, the same stages, in-memory and Postgres stores (pgx), CLI tools. Build and test results are recorded in the final report.
- Landing rebuilt for v2: new architecture, pipeline, stack, roadmap, links to the kaio-prism repo and the Vercel deployment.
- Screenshots captured from the live pages: `landing/src/assets/medosa-app.png` and `landing/src/assets/kaioken-app.png`. Kaioken lives at `https://kaioken.vercel.app/`; `kioken.app` does not resolve, so the live Kaioken site is used.
- Cards updated: Medosa (`https://medosa.app`) and Kaioken (`https://kaioken.vercel.app/` with its repo link).
- Vercel project `kaio-prism` relinked: root directory `landing`, framework Vite, build `npm run build`, output `dist`, Git repository connected to `BABTICH/kaio-prism`.

## Notes
- Project rule: do not use em dashes anywhere in text, comments, UI labels, or docs. Use hyphens, commas, or colons.
- The old code inside `archive/` predates this rule and still contains em dashes. It was moved, not rewritten, so history stays honest.
