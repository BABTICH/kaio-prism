"""Persistence: documents, chunks, traces, and optional object storage.

Two store implementations are provided. ``InMemoryStore`` is async-safe and is
used by tests and offline demos. ``PostgresStore`` imports psycopg lazily and
uses the ``rag_v2_*`` schema. Ingestion replaces a document's chunks in a
transaction, so a reindex never leaves a half-written corpus behind.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, Sequence

from .config import Config
from .embedding import format_pgvector
from .errors import StoreError
from .models import AnswerTrace, ChildChunk, Document, ParentChunk


class Store(Protocol):
    """Storage contract used by retrieval and the ingestion service."""

    async def upsert_document(self, document: Document) -> Document:
        """Insert or replace a document row."""

    async def get_document(self, document_id: str) -> Document | None:
        """Fetch one document."""

    async def list_documents(self) -> list[Document]:
        """List documents, newest first."""

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and its chunks."""

    async def replace_chunks(
        self,
        document_id: str,
        parents: Sequence[ParentChunk],
        children: Sequence[ChildChunk],
    ) -> None:
        """Atomically replace every chunk of a document."""

    async def list_parents(self, document_id: str | None = None) -> list[ParentChunk]:
        """List parents, optionally for one document."""

    async def list_children(self, document_id: str | None = None) -> list[ChildChunk]:
        """List children, optionally for one document."""

    async def add_trace(self, trace: AnswerTrace) -> None:
        """Append one answer trace."""

    async def list_traces(self, limit: int = 100) -> list[AnswerTrace]:
        """List recent traces, newest first."""


class InMemoryStore:
    """Async-safe in-memory storage."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._parents: dict[str, ParentChunk] = {}
        self._children: dict[str, ChildChunk] = {}
        self._traces: list[AnswerTrace] = []
        self._lock = asyncio.Lock()

    async def upsert_document(self, document: Document) -> Document:
        """Insert or replace a document, keeping insertion order stable."""
        async with self._lock:
            self._documents[document.id] = replace(document)
            return replace(document)

    async def get_document(self, document_id: str) -> Document | None:
        """Fetch one document."""
        async with self._lock:
            document = self._documents.get(document_id)
            return replace(document) if document else None

    async def list_documents(self) -> list[Document]:
        """List documents in reverse insertion order."""
        async with self._lock:
            return [replace(document) for document in reversed(list(self._documents.values()))]

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and every chunk that points at it."""
        async with self._lock:
            if document_id not in self._documents:
                return False
            del self._documents[document_id]
            for parent_id in [
                parent.id for parent in self._parents.values() if parent.document_id == document_id
            ]:
                del self._parents[parent_id]
            for child_id in [
                child.id for child in self._children.values() if child.document_id == document_id
            ]:
                del self._children[child_id]
            return True

    async def replace_chunks(
        self,
        document_id: str,
        parents: Sequence[ParentChunk],
        children: Sequence[ChildChunk],
    ) -> None:
        """Replace all chunks for a document in one lock-held swap."""
        async with self._lock:
            for parent_id in [
                parent.id for parent in self._parents.values() if parent.document_id == document_id
            ]:
                del self._parents[parent_id]
            for child_id in [
                child.id for child in self._children.values() if child.document_id == document_id
            ]:
                del self._children[child_id]
            for parent in parents:
                self._parents[parent.id] = parent
            for child in children:
                self._children[child.id] = child

    async def list_parents(self, document_id: str | None = None) -> list[ParentChunk]:
        """List parents in insertion order."""
        async with self._lock:
            parents = list(self._parents.values())
            if document_id is not None:
                parents = [parent for parent in parents if parent.document_id == document_id]
            return parents

    async def list_children(self, document_id: str | None = None) -> list[ChildChunk]:
        """List children in insertion order."""
        async with self._lock:
            children = list(self._children.values())
            if document_id is not None:
                children = [child for child in children if child.document_id == document_id]
            return children

    async def add_trace(self, trace: AnswerTrace) -> None:
        """Append one trace."""
        async with self._lock:
            self._traces.append(trace)

    async def list_traces(self, limit: int = 100) -> list[AnswerTrace]:
        """List recent traces, newest first."""
        async with self._lock:
            return list(reversed(self._traces[-max(1, limit) :]))


_WRITE_DOCUMENT_SQL = """
INSERT INTO rag_v2_documents
    (id, title, filename, r2_key, module_id, rag_module_id, semester_id, language, doc_kind,
     status, failure_reason, page_count, chunk_count, content_hash, created_at, updated_at)
VALUES
    (%(id)s, %(title)s, %(filename)s, %(r2_key)s, %(module_id)s, %(rag_module_id)s,
     %(semester_id)s, %(language)s, %(doc_kind)s, %(status)s, %(failure_reason)s,
     %(page_count)s, %(chunk_count)s, %(content_hash)s, COALESCE(%(created_at)s::timestamptz, NOW()),
     NOW())
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title,
    filename = EXCLUDED.filename,
    r2_key = EXCLUDED.r2_key,
    module_id = EXCLUDED.module_id,
    rag_module_id = EXCLUDED.rag_module_id,
    semester_id = EXCLUDED.semester_id,
    language = EXCLUDED.language,
    doc_kind = EXCLUDED.doc_kind,
    status = EXCLUDED.status,
    failure_reason = EXCLUDED.failure_reason,
    page_count = EXCLUDED.page_count,
    chunk_count = EXCLUDED.chunk_count,
    content_hash = EXCLUDED.content_hash,
    updated_at = NOW()
RETURNING id, title, filename, r2_key, module_id, rag_module_id, semester_id, language,
          doc_kind, status, failure_reason, page_count, chunk_count, content_hash,
          created_at, updated_at
"""

_DOCUMENT_COLUMNS = """
id, title, filename, r2_key, module_id, rag_module_id, semester_id, language, doc_kind,
status, failure_reason, page_count, chunk_count, content_hash, created_at, updated_at
"""


def _row_to_document(row: dict[str, Any]) -> Document:
    return Document(
        id=str(row["id"]),
        title=str(row.get("title") or ""),
        filename=str(row.get("filename") or ""),
        r2_key=str(row.get("r2_key") or ""),
        module_id=str(row["module_id"]) if row.get("module_id") else None,
        rag_module_id=str(row["rag_module_id"]) if row.get("rag_module_id") else None,
        semester_id=str(row["semester_id"]) if row.get("semester_id") else None,
        status=str(row.get("status") or "processing"),
        failure_reason=row.get("failure_reason"),
        page_count=row.get("page_count"),
        chunk_count=row.get("chunk_count"),
        content_hash=row.get("content_hash"),
        language=str(row.get("language") or "fr"),
        doc_kind=str(row.get("doc_kind") or "course"),
        created_at=str(row.get("created_at") or ""),
        updated_at=str(row.get("updated_at") or ""),
    )


class PostgresStore:
    """Postgres-backed store using psycopg, imported lazily."""

    def __init__(self, database_url: str) -> None:
        if not database_url.strip():
            raise StoreError("DATABASE_URL is required for PostgresStore")
        self.database_url = database_url

    async def _connect(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise StoreError(
                "psycopg is required for PostgresStore; install psycopg[binary]"
            ) from exc
        return await psycopg.AsyncConnection.connect(self.database_url, row_factory=dict_row)

    async def upsert_document(self, document: Document) -> Document:
        """Insert or update a document row."""
        params = {
            "id": document.id,
            "title": document.title,
            "filename": document.filename,
            "r2_key": document.r2_key,
            "module_id": document.module_id,
            "rag_module_id": document.rag_module_id,
            "semester_id": document.semester_id,
            "language": document.language,
            "doc_kind": document.doc_kind,
            "status": document.status,
            "failure_reason": document.failure_reason,
            "page_count": document.page_count,
            "chunk_count": document.chunk_count,
            "content_hash": document.content_hash,
            "created_at": document.created_at or None,
        }
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(_WRITE_DOCUMENT_SQL, params)
                row = await cursor.fetchone()
            await connection.commit()
            return _row_to_document(dict(row))
        except Exception as exc:
            await connection.rollback()
            raise StoreError(f"Failed to upsert document: {exc}") from exc
        finally:
            await connection.close()

    async def get_document(self, document_id: str) -> Document | None:
        """Fetch one document by id."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    f"SELECT {_DOCUMENT_COLUMNS} FROM rag_v2_documents WHERE id = %s",
                    (document_id,),
                )
                row = await cursor.fetchone()
            return _row_to_document(dict(row)) if row else None
        finally:
            await connection.close()

    async def list_documents(self) -> list[Document]:
        """List documents, newest first."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    f"SELECT {_DOCUMENT_COLUMNS} FROM rag_v2_documents "
                    "ORDER BY created_at DESC, id DESC"
                )
                rows = await cursor.fetchall()
            return [_row_to_document(dict(row)) for row in rows]
        finally:
            await connection.close()

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document; chunks cascade."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute("DELETE FROM rag_v2_documents WHERE id = %s", (document_id,))
                deleted = cursor.rowcount > 0
            await connection.commit()
            return deleted
        except Exception as exc:
            await connection.rollback()
            raise StoreError(f"Failed to delete document: {exc}") from exc
        finally:
            await connection.close()

    async def replace_chunks(
        self,
        document_id: str,
        parents: Sequence[ParentChunk],
        children: Sequence[ChildChunk],
    ) -> None:
        """Replace every chunk of a document inside one transaction."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    "DELETE FROM rag_v2_child_chunks WHERE document_id = %s", (document_id,)
                )
                await cursor.execute(
                    "DELETE FROM rag_v2_parent_chunks WHERE document_id = %s", (document_id,)
                )
                for parent in parents:
                    await cursor.execute(
                        "INSERT INTO rag_v2_parent_chunks "
                        "(id, document_id, chunk_index, section_path, text_content) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (
                            parent.id,
                            parent.document_id,
                            parent.chunk_index,
                            parent.section_path,
                            parent.text_content,
                        ),
                    )
                for child in children:
                    if child.embedding is None:
                        raise StoreError(f"Child {child.id} has no embedding")
                    await cursor.execute(
                        "INSERT INTO rag_v2_child_chunks "
                        "(id, document_id, parent_chunk_id, chunk_index, section_path, text_content, "
                        "contextual_header, embedding) VALUES "
                        "(%s, %s, %s, %s, %s, %s, %s, %s::vector)",
                        (
                            child.id,
                            child.document_id,
                            child.parent_chunk_id,
                            child.chunk_index,
                            child.section_path,
                            child.text_content,
                            child.contextual_header,
                            format_pgvector(child.embedding),
                        ),
                    )
            await connection.commit()
        except Exception as exc:
            await connection.rollback()
            raise StoreError(f"Failed to replace chunks: {exc}") from exc
        finally:
            await connection.close()

    async def list_parents(self, document_id: str | None = None) -> list[ParentChunk]:
        """List parents, optionally for one document."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                if document_id is None:
                    await cursor.execute(
                        "SELECT id, document_id, chunk_index, section_path, text_content "
                        "FROM rag_v2_parent_chunks ORDER BY document_id, chunk_index"
                    )
                else:
                    await cursor.execute(
                        "SELECT id, document_id, chunk_index, section_path, text_content "
                        "FROM rag_v2_parent_chunks WHERE document_id = %s ORDER BY chunk_index",
                        (document_id,),
                    )
                rows = await cursor.fetchall()
            return [
                ParentChunk(
                    id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    chunk_index=int(row["chunk_index"]),
                    section_path=row.get("section_path"),
                    text_content=str(row.get("text_content") or ""),
                )
                for row in rows
            ]
        finally:
            await connection.close()

    async def list_children(self, document_id: str | None = None) -> list[ChildChunk]:
        """List children with embeddings, optionally for one document."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                columns = (
                    "id, document_id, parent_chunk_id, chunk_index, section_path, text_content, "
                    "contextual_header, embedding::text AS embedding"
                )
                if document_id is None:
                    await cursor.execute(
                        f"SELECT {columns} FROM rag_v2_child_chunks "
                        "ORDER BY document_id, chunk_index"
                    )
                else:
                    await cursor.execute(
                        f"SELECT {columns} FROM rag_v2_child_chunks "
                        "WHERE document_id = %s ORDER BY chunk_index",
                        (document_id,),
                    )
                rows = await cursor.fetchall()
            children: list[ChildChunk] = []
            for row in rows:
                raw_embedding = row.get("embedding")
                embedding = json.loads(raw_embedding) if isinstance(raw_embedding, str) else None
                children.append(
                    ChildChunk(
                        id=str(row["id"]),
                        document_id=str(row["document_id"]),
                        parent_chunk_id=str(row["parent_chunk_id"]),
                        chunk_index=int(row["chunk_index"]),
                        section_path=row.get("section_path"),
                        text_content=str(row.get("text_content") or ""),
                        contextual_header=row.get("contextual_header"),
                        embedding=[float(value) for value in embedding] if embedding else None,
                    )
                )
            return children
        finally:
            await connection.close()

    async def add_trace(self, trace: AnswerTrace) -> None:
        """Insert one trace row."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    "INSERT INTO rag_v2_answer_traces "
                    "(id, user_id, query, outcome, cited_chunk_ids, top_score, gate, latency_ms, "
                    "created_at) VALUES (gen_random_uuid(), %s::uuid, %s, %s, %s::uuid[], %s, %s, %s, NOW())",
                    (
                        trace.user_id or "00000000-0000-0000-0000-000000000000",
                        trace.query,
                        trace.outcome,
                        list(trace.cited_chunk_ids),
                        trace.top_score,
                        trace.gate,
                        trace.latency_ms,
                    ),
                )
            await connection.commit()
        except Exception as exc:
            await connection.rollback()
            raise StoreError(f"Failed to write trace: {exc}") from exc
        finally:
            await connection.close()

    async def list_traces(self, limit: int = 100) -> list[AnswerTrace]:
        """List recent traces."""
        connection = await self._connect()
        try:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    "SELECT query, outcome, gate, cited_chunk_ids, top_score, latency_ms, created_at "
                    "FROM rag_v2_answer_traces ORDER BY created_at DESC LIMIT %s",
                    (max(1, limit),),
                )
                rows = await cursor.fetchall()
            return [
                AnswerTrace(
                    query=str(row.get("query") or ""),
                    outcome=str(row.get("outcome") or ""),
                    gate=row.get("gate"),
                    cited_chunk_ids=[str(value) for value in row.get("cited_chunk_ids") or []],
                    top_score=row.get("top_score"),
                    latency_ms=int(row.get("latency_ms") or 0),
                    created_at=str(row.get("created_at") or ""),
                )
                for row in rows
            ]
        finally:
            await connection.close()


# ---------------------------------------------------------------------------
# Object storage
# ---------------------------------------------------------------------------


class ObjectStore(Protocol):
    """Raw extracted-text storage used for reindex."""

    async def put_text(self, key: str, text: str, content_type: str = "text/plain") -> None:
        """Store text under a key."""

    async def get_text(self, key: str) -> str:
        """Read text stored under a key."""

    async def delete(self, key: str) -> None:
        """Delete a key if it exists."""


class LocalObjectStore:
    """A local directory implementing the object store contract."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def _path(self, key: str) -> Path:
        safe = key.replace("\\", "/").lstrip("/")
        path = (self.root / safe).resolve()
        if self.root not in path.parents and path != self.root:
            raise StoreError(f"Object key escapes storage root: {key}")
        return path

    async def put_text(self, key: str, text: str, content_type: str = "text/plain") -> None:
        """Write text to disk without blocking the event loop."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_text, text, encoding="utf-8")

    async def get_text(self, key: str) -> str:
        """Read text from disk."""
        path = self._path(key)
        if not path.exists():
            raise StoreError(f"Object not found: {key}")
        return await asyncio.to_thread(path.read_text, encoding="utf-8")

    async def delete(self, key: str) -> None:
        """Delete a file if present."""
        path = self._path(key)
        if path.exists():
            await asyncio.to_thread(path.unlink)


class R2ObjectStore:
    """Cloudflare R2 / S3-compatible object store using boto3 lazily."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client: Any | None = None

    def _client_or_create(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise StoreError("boto3 is required for R2ObjectStore; install boto3") from exc
        endpoint = f"https://{self.config.r2_account_id}.r2.cloudflarestorage.com"
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=self.config.r2_access_key_id,
            aws_secret_access_key=self.config.r2_secret_access_key,
            region_name="auto",
        )
        return self._client

    async def put_text(self, key: str, text: str, content_type: str = "text/plain") -> None:
        """Upload text to R2."""
        client = self._client_or_create()
        await asyncio.to_thread(
            client.put_object,
            Bucket=self.config.r2_bucket_name,
            Key=key,
            Body=text.encode("utf-8"),
            ContentType=content_type,
        )

    async def get_text(self, key: str) -> str:
        """Download text from R2."""
        client = self._client_or_create()

        def read() -> str:
            response = client.get_object(Bucket=self.config.r2_bucket_name, Key=key)
            return response["Body"].read().decode("utf-8")

        return await asyncio.to_thread(read)

    async def delete(self, key: str) -> None:
        """Delete an R2 object."""
        client = self._client_or_create()
        await asyncio.to_thread(
            client.delete_object,
            Bucket=self.config.r2_bucket_name,
            Key=key,
        )


def build_object_store(config: Config) -> ObjectStore:
    """Use R2 only when fully configured; otherwise use the local directory."""
    if (
        config.object_store == "r2"
        and config.r2_account_id
        and config.r2_access_key_id
        and config.r2_secret_access_key
        and config.r2_bucket_name
    ):
        return R2ObjectStore(config)
    return LocalObjectStore(config.storage_path())


__all__ = [
    "Store",
    "InMemoryStore",
    "PostgresStore",
    "ObjectStore",
    "LocalObjectStore",
    "R2ObjectStore",
    "build_object_store",
]

