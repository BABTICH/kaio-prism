# Handoff: Medosa RAG v2 consolidation

Working directory: `d:\project\prism rag`

## Original request (from user)
- `d:\project\prism rag\rag-system-export` (Medosa RAG v2, Rust) is the **final version**.
- Update the RAG webpage:
  - Repo: https://github.com/BABTICH/kaio-rag.git
  - Live: https://prism-rag-kaio.vercel.app/ (link it with the repo on Vercel)
- Update the link in the landing page for `medosa.app`. `kioken` is the same.
- Update the cards of these 2 (medosa.app and kioken): take screenshots of the real pages and use them. Also update the repo link.
- Archive the 2 old implementations (Python and Go).
- Make 2 new copies of the final version, one in Python and one in Go.
- Use the "hydrogen" subagent for fast work.

## Interview answers (given by the user)
| Question | Answer |
|---|---|
| Purpose | All: showcase/reference, production, exploration |
| Locations | Let the team locate files in `d:\project\prism rag`; clone kaio-rag repo as needed |
| Archive method | Move old versions into an archive folder inside `d:\project\prism rag` |
| Python/Go copies scope | Team decides (suggested default: full feature parity: HTTP API, ingestion, hybrid retrieval, rerank, abstain gate, cited generation, claim verification, repair loop, DB/R2) |
| Git | Commit and push if credentials exist, otherwise local commits only |
| Restrictions | None |
| Extra tests | Team decides; use existing `eval/` harness, `mock_llm_relay.py`, `test-corpora/` |

## Task prompt drafted by the Teamwork agent (pending approval)
### R1. Archive
Keep `rag-system-export` intact and unmodified. Move the 2 older Python and Go implementations into an archive folder inside `d:\project\prism rag`.

### R2. New Python and Go copies
Create new Python and Go versions of the final Rust system inside `d:\project\prism rag`. Structure and scope chosen by the team.

### R3. Webpage and landing
- Find the webpage and landing files locally, or clone `https://github.com/BABTICH/kaio-rag.git`.
- Update the webpage for RAG v2 and link it with https://prism-rag-kaio.vercel.app/.
- Keep `medosa.app` and `kioken` links working.
- Capture screenshots of the real `medosa.app` and `kioken` pages and use them in the 2 cards.
- Update repository links.

### R4. Git
Commit and push to `https://github.com/BABTICH/kaio-rag.git` if credentials are available, otherwise prepare clean local commits.

## Verification resources
- `rag-system-export/eval/` (`run_eval.py`, `mock_llm_relay.py`, `corpus2/run_corpus2.py`)
- `rag-system-export/test-corpora/`

## Acceptance criteria
- [ ] `rag-system-export` unchanged.
- [ ] Old Python and Go versions moved to an archive folder.
- [ ] New Python and Go copies exist, build/import with no errors, and pass tests.
- [ ] Webpage reflects the final system, links to the Vercel URL and new repo URL, keeps `medosa.app` and `kioken` links.
- [ ] Both cards use non-empty screenshots from the real live pages, with no missing assets.
- [ ] Webpage builds cleanly and passes link, asset, and render checks.
- [ ] Changes committed and pushed (or ready as local commits).

## Status
Nothing has been executed yet. The Teamwork run is waiting for approval of the prompt above. No files were changed.

## Notes
- Project rule: do not use em dashes anywhere in text, comments, UI labels, or docs. Use hyphens, commas, or colons.
- Open item: the exact `kioken` URL is not confirmed; find it in the landing page source.
