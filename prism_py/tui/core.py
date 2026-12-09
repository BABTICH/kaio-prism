"""
UI-agnostic operations for the PRISM console.

Everything that talks to MongoDB, the ingestion pipeline or the retrieval stack
lives here and *returns* results. Nothing in this module prints, so the REPL and
the full-screen Textual interface can share one implementation instead of
maintaining two copies of the same logic that drift apart.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import bootstrap
from .config import Config

logger = logging.getLogger(__name__)

# Turns of conversation given to the answering model. Retrieval still uses only
# the current message - history-aware rewriting is not implemented.
HISTORY_TURNS = 6


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s_-]", "", text)
    return re.sub(r"[\s-]+", "_", text)


# ── Return types ─────────────────────────────────────────────────────────────


@dataclass
class Outcome:
    """Result of an action that either worked or did not."""

    ok: bool
    message: str


@dataclass
class ModuleRow:
    slug: str
    name: str
    document_count: int
    chunk_count: int
    active: bool


@dataclass
class DocumentRow:
    filename: str
    status: str
    page_count: Optional[int]
    chunk_count: Optional[int]
    error_message: str


@dataclass
class ChatTurn:
    """One question, its retrieval diagnostics, and the answer.

    The diagnostics travel with the answer rather than being logged separately:
    a response built on ungraded or degraded context reads exactly like a good
    one, so the flags have to reach whatever renders the answer.
    """

    question: str
    answer: Optional[str] = None
    error: Optional[str] = None
    chunks: List[str] = field(default_factory=list)
    source_found: bool = False
    graded: bool = False
    degraded: bool = False
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    route: str = "simple"
    sub_questions: List[str] = field(default_factory=list)
    unresolved: List[str] = field(default_factory=list)
    steps: List[Any] = field(default_factory=list)


# ── Core ─────────────────────────────────────────────────────────────────────


class PrismCore:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.connected = False
        self.ready = False
        self.mongo_client: Any = None
        self.history: List[Dict[str, str]] = []

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def install(self) -> Outcome:
        """Synthesise the ``app`` package so PRISM imports resolve.

        Returns an Outcome rather than raising. Importing the PRISM modules pulls
        in pydantic, beanie and pymongo, so a missing dependency surfaces here -
        and in a full-screen UI an exception during startup kills the app with a
        traceback the user cannot read. A failed load must be reportable.
        """
        try:
            bootstrap.install(self.config)
        except Exception as exc:
            logger.debug("bootstrap failed", exc_info=True)
            return Outcome(
                False,
                f"Could not load the PRISM modules: {exc}. "
                "Install dependencies: pip install motor beanie pydantic pypdf httpx",
            )
        self.ready = True
        return Outcome(True, "")

    async def shutdown(self) -> None:
        await bootstrap.shutdown()
        if self.mongo_client is not None:
            self.mongo_client.close()
            self.mongo_client = None

    async def connect(self) -> Outcome:
        if not self.ready:
            return Outcome(False, "PRISM modules are not loaded - see the startup error.")

        missing = self.config.missing_required()
        if missing:
            return Outcome(
                False,
                "Missing settings: " + ", ".join(f.key for f in missing),
            )

        try:
            from motor.motor_asyncio import AsyncIOMotorClient
            from beanie import init_beanie
            from app.models.rag import PDFDocument, RAGModule, TextEmbedding
        except ImportError as exc:
            return Outcome(
                False,
                f"Missing dependency: {exc}. pip install motor beanie pypdf httpx",
            )

        uri = str(self.config.get("mongodb_uri"))
        dbname = str(self.config.get("mongodb_db") or "medcore")

        try:
            if self.mongo_client is not None:
                self.mongo_client.close()
            self.mongo_client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=8000)
            await self.mongo_client.admin.command("ping")
            await init_beanie(
                database=self.mongo_client.get_database(dbname),
                document_models=[PDFDocument, TextEmbedding, RAGModule],
            )
        except Exception as exc:
            self.connected = False
            return Outcome(False, f"Connection failed: {exc}")

        self.connected = True
        note = ""
        if not str(self.config.get("redis_url", "")).strip():
            note = " (no redis_url - retrieval cache disabled)"
        return Outcome(True, f"Connected to {dbname}.{note}")

    # ── Modules ──────────────────────────────────────────────────────────────

    async def _resolve_active(self) -> Any:
        """Return the active RAGModule, or raise RuntimeError explaining why not."""
        from app.models.rag import RAGModule

        slug = str(self.config.get("active_module", "")).strip()
        if not slug:
            raise RuntimeError("No active module selected.")
        module = await RAGModule.find_one(RAGModule.slug == slug)
        if module is None:
            raise RuntimeError(f"Module '{slug}' no longer exists.")
        return module

    async def list_modules(self) -> List[ModuleRow]:
        from app.models.rag import RAGModule

        active = self.config.get("active_module")
        modules = await RAGModule.find().sort("-updated_at").to_list()
        return [
            ModuleRow(
                slug=m.slug,
                name=m.name,
                document_count=m.document_count,
                chunk_count=m.chunk_count,
                active=(m.slug == active),
            )
            for m in modules
        ]

    async def create_module(self, name: str) -> Outcome:
        from app.models.rag import RAGModule

        name = name.strip()
        if not name:
            return Outcome(False, "Module name cannot be empty.")

        slug = slugify(name)
        if await RAGModule.find_one(RAGModule.slug == slug):
            return Outcome(False, f"Module '{slug}' already exists.")

        await RAGModule(name=name, slug=slug).insert()
        self.config.set("active_module", slug)
        return Outcome(True, f"Created '{slug}' and made it active.")

    async def set_active_module(self, slug: str) -> Outcome:
        from app.models.rag import RAGModule

        slug = slugify(slug)
        if not await RAGModule.find_one(RAGModule.slug == slug):
            return Outcome(False, f"No module '{slug}'.")
        self.config.set("active_module", slug)
        return Outcome(True, f"Active module: {slug}")

    # ── Documents ────────────────────────────────────────────────────────────

    async def list_documents(self) -> List[DocumentRow]:
        from app.models.rag import PDFDocument

        module = await self._resolve_active()
        docs = (
            await PDFDocument.find(PDFDocument.module_id == module.id)
            .sort("-created_at")
            .to_list()
        )
        return [
            DocumentRow(
                filename=d.filename,
                status=d.status,
                page_count=d.page_count,
                chunk_count=d.chunk_count,
                error_message=d.error_message or "",
            )
            for d in docs
        ]

    async def import_pdf(self, path_str: str) -> Outcome:
        """Ingest a local PDF into the active module.

        The file is read into memory and processed directly - no object storage
        is involved, so the TUI needs no R2 credentials.
        """
        from beanie import PydanticObjectId
        from app.models.rag import PDFDocument
        from app.services.pdf_pipeline import process_pdf

        path = Path(path_str.strip().strip('"').strip("'"))
        if not path.exists():
            return Outcome(False, f"No such file: {path}")
        if path.suffix.lower() != ".pdf":
            return Outcome(False, "Only PDF files are supported.")

        module = await self._resolve_active()
        data = path.read_bytes()

        doc = PDFDocument(
            filename=path.name,
            r2_key=f"local://{path.name}",
            uploaded_by=PydanticObjectId(),
            module_id=module.id,
            status="processing",
        )
        await doc.insert()

        started = time.perf_counter()
        await process_pdf(data, doc, module.id)
        elapsed = time.perf_counter() - started

        await doc.sync()
        if doc.status == "ready":
            return Outcome(
                True,
                f"{path.name} ready in {elapsed:.1f}s - "
                f"{doc.child_chunk_count} child / {doc.parent_chunk_count} parent "
                f"chunks over {doc.page_count} pages.",
            )
        return Outcome(False, f"Ingestion failed: {doc.error_message}")

    # ── Chat ─────────────────────────────────────────────────────────────────

    async def ask(self, question: str) -> ChatTurn:
        """Retrieve context for *question* and answer from it."""
        turn = ChatTurn(question=question)

        try:
            module = await self._resolve_active()
        except RuntimeError as exc:
            turn.error = str(exc)
            return turn

        module_id = str(module.id)
        top_k = int(self.config.get("top_k", 5))
        n_variants = int(self.config.get("n_variants", 1))
        mode = str(self.config.get("mode", "simple"))

        started = time.perf_counter()
        try:
            if mode == "agent":
                from app.services.rag_agent import answer_query

                result = await answer_query(
                    query=question, module_id=module_id,
                    top_k=top_k, n_variants=n_variants,
                )
                turn.route = result.route
                turn.sub_questions = list(result.sub_questions)
                turn.unresolved = list(result.unresolved)
                turn.steps = list(result.steps)
            else:
                from app.services.rag_service import retrieve_context

                result = await retrieve_context(
                    query=question, module_id=module_id,
                    top_k=top_k, n_variants=n_variants,
                )
        except Exception as exc:
            turn.error = f"Retrieval failed: {exc}"
            logger.debug("retrieval failed", exc_info=True)
            return turn

        turn.retrieval_s = time.perf_counter() - started
        turn.chunks = list(result.chunks)
        turn.source_found = result.source_found
        turn.graded = result.graded
        turn.degraded = result.degraded

        started = time.perf_counter()
        answer, error = await self._generate(question, turn.chunks, turn.source_found)
        turn.generation_s = time.perf_counter() - started
        turn.answer, turn.error = answer, error

        if answer:
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            del self.history[: max(0, len(self.history) - HISTORY_TURNS * 2)]

        return turn

    async def _generate(
        self, question: str, chunks: List[str], source_found: bool
    ) -> tuple[Optional[str], Optional[str]]:
        model = str(self.config.get("chat_model", "")).strip()
        if not model:
            return None, "No chat_model configured."

        from app.services.rag_service import build_rag_context

        context = build_rag_context(chunks)

        # This instruction is the point of the whole architecture. The corrective
        # gate filters irrelevant context; if the model is then free to answer
        # from training data anyway, that filtering bought nothing, because the
        # user cannot tell a grounded answer from a fluent guess.
        system = (
            "You answer questions using ONLY the reference material provided "
            "below. If the material does not contain the answer, say so plainly "
            "and stop - never fill the gap from general knowledge. Do not add "
            "claims the material does not support.\n\n"
        )
        if not source_found:
            system += (
                "IMPORTANT: retrieval found no relevant source for this question. "
                "Tell the user the knowledge base does not cover it. Do not "
                "answer from general knowledge.\n\n"
            )
        system += f"REFERENCE MATERIAL:\n{context}"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        messages.extend(self.history[-HISTORY_TURNS * 2:])
        messages.append({"role": "user", "content": question})

        try:
            import httpx
            from app.services.medbot import _get_http_client

            client = _get_http_client()
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.config.get('openrouter_api_key')}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2,
                    "stream": False,
                },
                timeout=120.0,
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"].strip()
            return (text or "(empty response)"), None
        except httpx.HTTPStatusError as exc:
            return None, (
                f"Chat model returned {exc.response.status_code}: "
                f"{exc.response.text[:200]}"
            )
        except Exception as exc:
            logger.debug("generation failed", exc_info=True)
            return None, f"Generation failed: {exc}"

    # ── Evaluation ───────────────────────────────────────────────────────────

    async def run_eval(self, golden_path: str, configs: List[str]) -> List[Any]:
        import rag_eval

        module = await self._resolve_active()
        cases = rag_eval.load_golden_set(golden_path)
        return await rag_eval.run_matrix(
            cases=cases,
            configs=configs,
            module_id=str(module.id),
            top_k=int(self.config.get("top_k", 5)),
        )
