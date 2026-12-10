"""FastAPI surface for Kaio Prism v2."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .config import Config
from .errors import PrismError
from .service import RagService


class SearchBody(BaseModel):
    """Request body for ``POST /api/v1/rag/search``."""

    query: str = ""
    module_id: str | None = None
    rag_module_id: str | None = None
    document_id: str | None = None
    limit: int | None = None


def _document_payload(document: Any) -> dict[str, Any]:
    return document.public_dict()


def create_app(service: RagService | None = None) -> FastAPI:
    """Build the ASGI application. A service can be injected for tests."""
    runtime = service if service is not None else RagService.from_config(Config.from_env())
    app = FastAPI(
        title="Kaio Prism v2",
        version="2.0.0",
        description="Structure-aware retrieval with grounded, verified answers.",
    )
    app.state.rag_service = runtime

    @app.exception_handler(PrismError)
    async def prism_error_handler(_request: Request, error: PrismError) -> JSONResponse:
        return JSONResponse(
            status_code=getattr(error, "status_code", 500),
            content={"detail": error.message},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/rag/documents/ingest")
    async def ingest_document(request: Request) -> dict[str, Any]:
        content_type = (request.headers.get("content-type") or "").lower()
        if content_type.startswith("application/json"):
            payload = await request.json()
            if not isinstance(payload, dict):
                return JSONResponse(status_code=400, content={"detail": "invalid JSON body"})
            filename = str(payload.get("filename") or "").strip()
            if not filename:
                return JSONResponse(status_code=400, content={"detail": "filename is required"})
            common = {
                "title": payload.get("title"),
                "module_id": payload.get("module_id"),
                "rag_module_id": payload.get("rag_module_id"),
                "semester_id": payload.get("semester_id"),
                "document_id": payload.get("document_id"),
            }
            encoded = payload.get("content_base64")
            if isinstance(encoded, str) and encoded.strip():
                try:
                    data = base64.b64decode(encoded)
                except (binascii.Error, ValueError) as exc:
                    return JSONResponse(
                        status_code=400, content={"detail": f"invalid content_base64: {exc}"}
                    )
                document = await runtime.ingest_bytes(filename, data, **common)
            else:
                content = payload.get("content")
                if not isinstance(content, str):
                    return JSONResponse(
                        status_code=400,
                        content={"detail": "content or content_base64 is required"},
                    )
                document = await runtime.ingest_text(filename, content, **common)
        else:
            data = await request.body()
            if not data:
                return JSONResponse(status_code=400, content={"detail": "empty upload"})
            filename = (request.query_params.get("filename") or "").strip()
            if not filename:
                return JSONResponse(status_code=400, content={"detail": "filename is required"})
            document = await runtime.ingest_bytes(
                filename,
                data,
                title=request.query_params.get("title"),
                module_id=request.query_params.get("module_id"),
                rag_module_id=request.query_params.get("rag_module_id"),
                semester_id=request.query_params.get("semester_id"),
            )
        return _document_payload(document)

    @app.get("/api/v1/rag/documents")
    async def list_documents() -> list[dict[str, Any]]:
        documents = await runtime.list_documents()
        return [_document_payload(document) for document in documents]

    @app.get("/api/v1/rag/documents/{document_id}")
    async def get_document(document_id: str) -> dict[str, Any]:
        document = await runtime.get_document(document_id)
        return _document_payload(document)

    @app.get("/api/v1/rag/documents/{document_id}/status")
    async def document_status(document_id: str) -> dict[str, Any]:
        document = await runtime.get_document(document_id)
        return {
            "id": document.id,
            "status": document.status,
            "failure_reason": document.failure_reason,
            "chunk_count": document.chunk_count,
        }

    @app.post("/api/v1/rag/documents/{document_id}/reindex")
    async def reindex_document(document_id: str) -> dict[str, Any]:
        document = await runtime.reindex(document_id)
        return _document_payload(document)

    @app.post("/api/v1/rag/search")
    async def search(body: SearchBody) -> dict[str, Any]:
        if not body.query.strip():
            return JSONResponse(status_code=400, content={"detail": "query must not be empty"})
        response = await runtime.search(
            body.query,
            module_id=body.module_id,
            rag_module_id=body.rag_module_id,
            document_id=body.document_id,
            limit=body.limit,
        )
        return response.to_dict()

    return app


app = create_app()
