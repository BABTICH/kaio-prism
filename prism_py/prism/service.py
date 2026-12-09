"""RAG v2 orchestration.

Order of operations:

``embed query -> retrieve (RRF) -> rerank -> gate -> label passages -> ground``
``-> write exactly one answer trace``

Ingestion lives here too because it shares the embedder, store, and policy with
search: parse, chunk, embed children, replace chunks atomically, and mark the
document ready.
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Sequence

from .chunking import chunk_document, content_hash
from .config import Config
from .embedding import Embedder, build_embedder
from .errors import BadRequestError, EmbeddingError, NotFoundError, UnsupportedFormatError
from .formats import DocumentFormat, display_title
from .gate import AbstainGate, decide_abstain, decide_on_scale
from .grounding import ground_answer
from .models import (
    AnswerTrace,
    ChildChunk,
    CitationContext,
    Document,
    HydratedPassage,
    ParentChunk,
    RelevanceScale,
    RetrievalScope,
    SearchResponse,
    SearchSource,
    VerificationReport,
)
from .rerank import LlmReranker, Reranker, fallback_outcome
from .retrieval import InMemoryRetriever, PostgresRetriever, Retriever
from .storage import (
    InMemoryStore,
    ObjectStore,
    PostgresStore,
    Store,
    build_object_store,
)
from .verify import HttpVerifier

LOGGER = logging.getLogger("prism.service")

UNKNOWN_SOURCE_TITLE = "unknown source"


@dataclass(frozen=True, slots=True)
class Policy:
    """Orchestration tunables."""

    rerank_candidates: int = 28
    snippet_chars: int = 480


def snippet(text: str, max_chars: int) -> str:
    """First ``max_chars`` characters, cut at a word boundary."""
    trimmed = text.strip()
    if len(trimmed) <= max_chars:
        return trimmed
    head = trimmed[:max_chars]
    cut = head.rfind(" ")
    if cut > max_chars // 2:
        head = head[:cut]
    return head.rstrip() + "..."


class HttpGenerator:
    """Non-streaming grounded generation against an OpenAI-compatible API."""

    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client

    def _client_or_create(self) -> Any:
        if self._client is not None:
            return self._client
        import httpx

        self._client = httpx.AsyncClient(timeout=self.config.verify_timeout_seconds)
        return self._client

    async def generate(self, system_prompt: str, user_message: str) -> str:
        """Ask the generator for one grounded answer."""
        body = {
            "model": self.config.llm_flash_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": self.config.generate_temperature,
            "stream": False,
            "max_tokens": self.config.generate_max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "HTTP-Referer": self.config.provider_http_referer,
            "X-Title": self.config.provider_title,
        }
        response = await self._client_or_create().post(
            self.config.chat_url,
            json=body,
            headers=headers,
            timeout=self.config.verify_timeout_seconds,
        )
        if int(response.status_code) < 200 or int(response.status_code) >= 300:
            raise RuntimeError(
                f"generation error ({response.status_code}): {response.text[:500]}"
            )
        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"generation response had no message content: {exc}") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("generation response was empty")
        return content

    __call__ = generate


class RagService:
    """The Prism orchestrator and document ingestion service."""

    def __init__(
        self,
        config: Config,
        store: Store,
        retriever: Retriever | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        gate: AbstainGate | None = None,
        generator: Callable[[str, str], Awaitable[str]] | None = None,
        verifier: Callable[[str, Sequence[HydratedPassage]], Awaitable[VerificationReport]]
        | None = None,
        object_store: ObjectStore | None = None,
        policy: Policy | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.embedder = embedder or build_embedder(config)
        self.reranker = reranker or LlmReranker(config)
        self.gate = gate or AbstainGate()
        self.generator = generator or HttpGenerator(config)
        self.verifier = verifier or HttpVerifier(config)
        self.object_store = object_store or build_object_store(config)
        self.policy = policy or Policy(rerank_candidates=config.rerank_candidates)
        if retriever is not None:
            self.retriever = retriever
        elif isinstance(store, InMemoryStore):
            self.retriever = InMemoryRetriever(store)
        else:
            self.retriever = PostgresRetriever(config.database_url, config)

    @classmethod
    def from_config(cls, config: Config) -> "RagService":
        """Build the production wiring for the given configuration."""
        store: Store
        if config.store_backend == "postgres":
            store = PostgresStore(config.database_url)
        else:
            store = InMemoryStore()
        return cls(config=config, store=store)

    # ---------------------------------------------------------------- search

    def _clamp_limit(self, limit: int | None) -> int:
        value = self.config.default_search_limit if limit is None else int(limit)
        return max(1, min(self.config.max_search_limit, value))

    async def search(
        self,
        query: str,
        module_id: str | None = None,
        rag_module_id: str | None = None,
        document_id: str | None = None,
        limit: int | None = None,
    ) -> SearchResponse:
        """Run the complete pipeline for one question."""
        started = time.perf_counter()
        cleaned = query.strip()
        if not cleaned:
            raise BadRequestError("query must not be empty")

        clamped = self._clamp_limit(limit)
        scope = RetrievalScope(
            document_id=document_id or None,
            module_id=module_id or None,
            rag_module_id=rag_module_id or None,
        )

        def latency() -> int:
            return int((time.perf_counter() - started) * 1000)

        try:
            query_vector = await self.embedder.embed_query(cleaned)
        except BadRequestError:
            raise
        except Exception as exc:
            LOGGER.warning("Embedding failed: %s", exc)
            await self._write_trace(
                cleaned,
                "refused",
                "embedding_error",
                [],
                0.0,
                latency(),
            )
            return SearchResponse(
                answer=None,
                sources=[],
                abstained=True,
                gate="embedding_error",
                latency_ms=latency(),
            )

        try:
            retrieval = await self.retriever.retrieve(
                cleaned,
                query_vector,
                scope,
                self.policy.rerank_candidates,
            )
        except Exception as exc:
            await self._write_trace(cleaned, "error", "retrieval_error", [], None, latency())
            LOGGER.exception("Retrieval failed: %s", exc)
            raise

        if not retrieval.chunks:
            await self._write_trace(cleaned, "refused", "no_candidates", [], 0.0, latency())
            return SearchResponse(
                answer=None,
                sources=[],
                abstained=True,
                gate="no_candidates",
                latency_ms=latency(),
            )

        try:
            outcome = await self.reranker.rerank(cleaned, retrieval.chunks, keep=clamped)
        except Exception as exc:
            LOGGER.warning("Reranker failed, falling back to fusion order: %s", exc)
            outcome = fallback_outcome(retrieval.chunks, "", clamped)

        top_score = max((float(item.relevance) for item in outcome.ranked), default=0.0)
        decision = decide_on_scale(
            self.gate,
            outcome.ranked,
            scope,
            outcome.used_fallback,
            outcome.scale,
        )
        if not decision.passed or not decision.chunks:
            slug = decision.gate or "no_candidates"
            await self._write_trace(cleaned, "refused", slug, [], top_score, latency())
            return SearchResponse(
                answer=None,
                sources=[],
                abstained=True,
                gate=slug,
                latency_ms=latency(),
            )

        selected = decision.chunks[:clamped]
        passages, sources = await self._label_passages(selected, outcome.scale)
        context = CitationContext.new(passages)

        async def verifier_fn(answer: str) -> VerificationReport:
            try:
                return await self.verifier(answer, context.passages)
            except Exception as exc:
                LOGGER.warning("Verifier call failed; failing closed: %s", exc)
                return VerificationReport.inconclusive_report(f"verifier call failed: {exc}")

        run = await ground_answer(context, cleaned, self.generator, verifier_fn)

        if run.outcome.abstained_now:
            slug = run.outcome.gate_slug
            await self._write_trace(cleaned, "refused", slug, [], top_score, latency())
            return SearchResponse(
                answer=None,
                sources=[],
                abstained=True,
                gate=slug,
                latency_ms=latency(),
            )

        answer = run.outcome.answer or ""
        cited = run.outcome.cited_chunk_ids()
        await self._write_trace(cleaned, "answered", decision.gate, cited, top_score, latency())
        return SearchResponse(
            answer=answer,
            sources=sources,
            abstained=False,
            gate=decision.gate,
            latency_ms=latency(),
        )

    async def _label_passages(
        self,
        selected: Sequence[Any],
        scale: RelevanceScale,
    ) -> tuple[list[HydratedPassage], list[SearchSource]]:
        titles: dict[str, str] = {}
        passages: list[HydratedPassage] = []
        sources: list[SearchSource] = []
        for index, candidate in enumerate(selected, 1):
            chunk = candidate.chunk
            if chunk.document_id not in titles:
                document = await self.store.get_document(chunk.document_id)
                titles[chunk.document_id] = (
                    display_title(document.title, document.filename)
                    if document is not None
                    else UNKNOWN_SOURCE_TITLE
                )
            title = titles[chunk.document_id]
            relevance = float(candidate.relevance)
            normalized = (
                int(round(relevance * 100))
                if scale is RelevanceScale.ZERO_TO_ONE
                else int(round(relevance * 10))
            )
            citation_id = f"c{index}"
            passage = HydratedPassage(
                document_id=chunk.document_id,
                document_title=title,
                section_path=chunk.section_path,
                text=chunk.parent_text,
                relevance=normalized,
                parent_chunk_id=chunk.parent_chunk_id,
            )
            passages.append(passage)
            sources.append(
                SearchSource(
                    citation_id=citation_id,
                    document_id=chunk.document_id,
                    document_title=title,
                    section_path=chunk.section_path,
                    snippet=snippet(chunk.parent_text, self.config.snippet_chars),
                )
            )
        return passages, sources

    async def _write_trace(
        self,
        query: str,
        outcome: str,
        gate: str | None,
        cited: list[str],
        top_score: float | None,
        latency_ms: int,
    ) -> None:
        trace = AnswerTrace(
            query=query,
            outcome=outcome,
            gate=gate,
            cited_chunk_ids=list(cited),
            top_score=top_score,
            latency_ms=latency_ms,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            await self.store.add_trace(trace)
        except Exception as exc:  # a trace failure must never fail the answer
            LOGGER.warning("Failed to write answer trace: %s", exc)

    # ------------------------------------------------------------- ingestion

    async def list_documents(self) -> list[Document]:
        """List stored documents."""
        return await self.store.list_documents()

    async def get_document(self, document_id: str) -> Document:
        """Fetch one document or raise ``NotFoundError``."""
        document = await self.store.get_document(document_id)
        if document is None:
            raise NotFoundError(f"Document {document_id} not found")
        return document

    async def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        title: str | None = None,
        module_id: str | None = None,
        rag_module_id: str | None = None,
        semester_id: str | None = None,
        document_id: str | None = None,
    ) -> Document:
        """Extract text from bytes and ingest it."""
        try:
            fmt = DocumentFormat.require(filename)
        except ValueError as exc:
            raise UnsupportedFormatError(str(exc)) from exc
        if fmt is DocumentFormat.PDF:
            text = await self._extract_pdf(data)
        else:
            text = data.decode("utf-8", errors="replace")
        return await self.ingest_text(
            filename,
            text,
            title=title,
            module_id=module_id,
            rag_module_id=rag_module_id,
            semester_id=semester_id,
            document_id=document_id,
        )

    async def _extract_pdf(self, data: bytes) -> str:
        try:
            import pypdf
        except ImportError as exc:
            raise UnsupportedFormatError(
                "PDF ingestion requires the optional pypdf package"
            ) from exc
        reader = pypdf.PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(page for page in pages if page)
        if not text:
            raise BadRequestError("PDF contained no extractable text")
        return text

    async def ingest_text(
        self,
        filename: str,
        text: str,
        title: str | None = None,
        module_id: str | None = None,
        rag_module_id: str | None = None,
        semester_id: str | None = None,
        document_id: str | None = None,
    ) -> Document:
        """Chunk, embed, and store a text document."""
        try:
            fmt = DocumentFormat.require(filename)
        except ValueError as exc:
            raise UnsupportedFormatError(str(exc)) from exc
        cleaned = text.strip()
        if not cleaned:
            raise BadRequestError("document content must not be empty")

        now = datetime.now(timezone.utc).isoformat()
        existing = await self.store.get_document(document_id) if document_id else None
        identifier = document_id or (existing.id if existing else str(uuid.uuid4()))
        created_at = existing.created_at if existing else now
        resolved_title = (title or "").strip() or display_title("", filename)
        r2_key = f"rag-v2/{identifier}/{filename}"
        document = Document(
            id=identifier,
            title=resolved_title,
            filename=filename,
            r2_key=r2_key,
            module_id=module_id,
            rag_module_id=rag_module_id,
            semester_id=semester_id,
            status="processing",
            failure_reason=None,
            chunk_count=0,
            content_hash=content_hash(cleaned),
            created_at=created_at,
            updated_at=now,
            content=cleaned,
        )
        await self.store.upsert_document(document)

        try:
            await self.object_store.put_text(
                r2_key,
                cleaned,
                fmt.content_type,
            )
            parents = chunk_document(cleaned, fmt, document_key=identifier)
            child_texts: list[str] = []
            for parent in parents:
                parent.document_id = identifier
                for child in parent.child_chunks:
                    child.document_id = identifier
                    child_texts.append(child.text_content)
            embeddings = await self.embedder.embed_documents(child_texts)
            if len(embeddings) != len(child_texts):
                raise EmbeddingError(
                    f"Embedding count mismatch: expected {len(child_texts)}, got {len(embeddings)}"
                )
            flat_children: list[ChildChunk] = []
            position = 0
            for parent in parents:
                for child in parent.child_chunks:
                    child.embedding = embeddings[position]
                    position += 1
                    flat_children.append(child)
            await self.store.replace_chunks(identifier, parents, flat_children)
            document.status = "ready"
            document.chunk_count = len(flat_children)
            document.updated_at = datetime.now(timezone.utc).isoformat()
            return await self.store.upsert_document(document)
        except Exception as exc:
            document.status = "failed"
            document.failure_reason = str(exc)[:500]
            document.updated_at = datetime.now(timezone.utc).isoformat()
            try:
                await self.store.upsert_document(document)
            except Exception:
                pass
            raise

    async def reindex(self, document_id: str) -> Document:
        """Re-run chunking and embedding for an existing document."""
        document = await self.get_document(document_id)
        text = document.content
        if not text:
            try:
                text = await self.object_store.get_text(document.r2_key)
            except Exception as exc:
                raise NotFoundError(
                    f"Extracted text for document {document_id} is unavailable"
                ) from exc
        return await self.ingest_text(
            document.filename,
            text,
            title=document.title,
            module_id=document.module_id,
            rag_module_id=document.rag_module_id,
            semester_id=document.semester_id,
            document_id=document.id,
        )


__all__ = ["RagService", "Policy", "HttpGenerator", "snippet"]
