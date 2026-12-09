# Archive

This folder keeps the retired PRISM RAG implementations for reference. Nothing here is wired into the active system, the webpage, or the evaluation harness.

| Folder | What it is | Status |
|---|---|---|
| `python-v1/` | The first Python implementation: MongoDB Atlas hybrid search, Beanie models, grader, agent loop, TUI, and the old evaluation script. | Retired. Kept for history only. |
| `go-v1/` | A Go scaffold that only reached the package layout stage (`cmd/`, `internal/`). No Go source files were ever committed. | Retired. Kept as a marker. |

The final version is `rag-system-export/` (Rust, Medosa RAG v2). The active ports of that version live in `prism_py/` and `prism_go/` at the repository root.

Do not import from this folder. Interfaces, schema names, and model defaults are frozen at the point each implementation was retired.
