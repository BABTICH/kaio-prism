# /// script
# dependencies = ["fastapi", "uvicorn", "httpx"]
# ///
"""Deterministic mock OpenRouter relay for RAG end-to-end verification.

Serves:
  POST /api/v1/chat/completions   -> SSE stream; echoes the system prompt back as the "answer"
  POST /api/v1/embeddings         -> REAL embeddings proxied to OpenRouter (so retrieval is genuine)

Point the backend at this by setting OPENROUTER_API_URL=http://127.0.0.1:8099 and leaving the
real key in place (the relay forwards the auth header only for embeddings).

Every request is appended to .rag-mock-capture.jsonl so the exact prompt the model received
can be inspected afterwards. The "answer" is the first 4000 chars of the system prompt, which
lets a test assert on what context was injected.
"""
import json
import os
import pathlib
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

CAPTURE = pathlib.Path(__file__).with_name(".rag-mock-capture.jsonl")
REAL_OPENROUTER = "https://openrouter.ai/api/v1"

app = FastAPI()


def _record(kind: str, payload: dict) -> None:
    with CAPTURE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "kind": kind, "payload": payload},
                            ensure_ascii=False) + "\n")


@app.post("/api/v1/embeddings")
async def embeddings(request: Request):
    body = await request.body()
    headers = {"Authorization": request.headers.get("authorization", ""),
               "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=120.0) as client:
        upstream = await client.post(f"{REAL_OPENROUTER}/embeddings", content=body, headers=headers)
    _record("embeddings", {"status": upstream.status_code,
                           "request": json.loads(body or b"{}")})
    return JSONResponse(upstream.json(), status_code=upstream.status_code)


@app.post("/api/v1/chat/completions")
async def chat(request: Request):
    payload = await request.json()
    _record("chat", payload)

    messages = payload.get("messages", [])
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    answer = (f"[MOCK-LLM] system_prompt_chars={len(system)} user={user[:120]!r}\n"
              f"---BEGIN SYSTEM PROMPT---\n{system}\n---END SYSTEM PROMPT---")

    def sse():
        # Emit in small deltas to mimic a real stream.
        for i in range(0, len(answer), 60):
            chunk = {"choices": [{"delta": {"content": answer[i:i + 60]}}]}
            yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.get("/capture")
async def capture():
    if not CAPTURE.exists():
        return {"events": []}
    return {"events": [json.loads(line) for line in CAPTURE.read_text(encoding="utf-8").splitlines() if line.strip()]}


@app.post("/capture/reset")
async def capture_reset():
    if CAPTURE.exists():
        CAPTURE.unlink()
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("MOCK_PORT", "8099")), log_level="warning")
