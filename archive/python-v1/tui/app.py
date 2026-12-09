"""
Command REPL for PRISM RAG.

A thin presentation layer over :class:`~tui.core.PrismCore`, which is shared with
the full-screen Textual interface - the two front-ends differ only in rendering,
so behaviour cannot drift between them.

Anything typed that does not start with ``/`` is a question, sent through the
full retrieval pipeline and answered from the retrieved context.

Kept alongside the Textual UI because it stays usable where a full-screen app is
not: over a dumb terminal, inside a CI job, or piped to a file for a transcript.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, List

from . import ui
from .config import Config, FIELDS, mask
from .core import ChatTurn, PrismCore

logger = logging.getLogger(__name__)


class PrismTUI:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.core = PrismCore(config)
        self.running = True
        self._warned_followup = False

    # Presentation-layer view of connection state, kept for the tests and for
    # callers that only hold the REPL object.
    @property
    def connected(self) -> bool:
        return self.core.connected

    @property
    def history(self) -> List[dict]:
        return self.core.history

    @history.setter
    def history(self, value: List[dict]) -> None:
        self.core.history = value

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def run(self) -> int:
        ui.rule("PRISM RAG")
        ui.dim("Type /help for commands, or just ask a question. /quit to exit.")

        loaded = self.core.install()
        if not loaded.ok:
            ui.error(loaded.message)
            ui.dim("Configuration commands still work; /connect will not.")

        missing = self.config.missing_required()
        if not loaded.ok:
            pass
        elif missing:
            ui.warn("Configuration incomplete. Set these before connecting:")
            for field in missing:
                ui.say(f"    /set {field.key} <value>   - {field.help}")
        else:
            await self._cmd_connect([])

        try:
            while self.running:
                try:
                    line = await asyncio.to_thread(input, self._prompt())
                except (EOFError, KeyboardInterrupt):
                    ui.say()
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    await self._dispatch(line)
                except Exception as exc:
                    ui.error(f"{type(exc).__name__}: {exc}")
                    logger.debug("command failed", exc_info=True)
        finally:
            await self.core.shutdown()

        ui.dim("Bye.")
        return 0

    def _prompt(self) -> str:
        module = self.config.get("active_module") or "no-module"
        mode = self.config.get("mode")
        flag = "" if self.core.connected else " (offline)"
        return f"\n[{module}|{mode}{flag}] > "

    # ── Dispatch ─────────────────────────────────────────────────────────────

    async def _dispatch(self, line: str) -> None:
        if not line.startswith("/"):
            await self._cmd_chat(line)
            return

        parts = line[1:].split()
        command, args = parts[0].lower(), parts[1:]

        handlers = {
            "help": self._cmd_help,
            "config": self._cmd_config,
            "set": self._cmd_set,
            "connect": self._cmd_connect,
            "modules": self._cmd_modules,
            "new": self._cmd_new_module,
            "use": self._cmd_use,
            "import": self._cmd_import,
            "docs": self._cmd_docs,
            "eval": self._cmd_eval,
            "clear": self._cmd_clear,
            "quit": self._cmd_quit,
            "exit": self._cmd_quit,
        }

        handler = handlers.get(command)
        if handler is None:
            ui.error(f"Unknown command /{command}. Try /help.")
            return
        await handler(args)

    def _require_connection(self) -> bool:
        if not self.core.connected:
            ui.error("Not connected. Run /connect first.")
            return False
        return True

    # ── Commands: meta ───────────────────────────────────────────────────────

    async def _cmd_help(self, args: List[str]) -> None:
        ui.rule("commands")
        ui.table(
            ["command", "what it does"],
            [
                ("/config", "show current settings"),
                ("/set <key> <value>", "change a setting (saved immediately)"),
                ("/connect", "connect to MongoDB and initialise models"),
                ("/modules", "list knowledge modules"),
                ("/new <name>", "create a module"),
                ("/use <slug>", "scope chat and imports to a module"),
                ("/import <path.pdf>", "ingest a PDF into the active module"),
                ("/docs", "list documents in the active module"),
                ("/eval <goldens.json>", "run the evaluation harness"),
                ("/clear", "clear conversation history"),
                ("/quit", "exit"),
                ("<anything else>", "ask a question"),
            ],
        )
        ui.dim("Tunable settings: top_k, n_variants, mode (simple|agent), "
               "show_diagnostics")

    async def _cmd_config(self, args: List[str]) -> None:
        rows = []
        for field in FIELDS:
            value = str(self.config.get(field.key, ""))
            shown = mask(value) if field.secret else (value or "(unset)")
            rows.append((field.key, shown, field.label))
        for key in ("top_k", "n_variants", "mode", "show_diagnostics", "active_module"):
            rows.append((key, str(self.config.get(key)), ""))
        ui.table(["key", "value", "description"], rows, title="configuration")
        ui.dim(f"stored at {self.config.path}")

    async def _cmd_set(self, args: List[str]) -> None:
        if len(args) < 2:
            ui.error("Usage: /set <key> <value>")
            return
        key, raw = args[0], " ".join(args[1:])
        try:
            value = self.config.set(key, raw)
        except KeyError:
            ui.error(f"Unknown key '{key}'. Known keys: {', '.join(self.config.keys())}")
            return
        except ValueError as exc:
            ui.error(str(exc))
            return

        secret = any(f.key == key and f.secret for f in FIELDS)
        ui.ok(f"{key} = {mask(str(value)) if secret else value}")

        if key in {"mongodb_uri", "mongodb_db"} and self.core.connected:
            ui.dim("Run /connect to apply the new database settings.")

    async def _cmd_clear(self, args: List[str]) -> None:
        self.core.history.clear()
        ui.ok("Conversation history cleared.")

    async def _cmd_quit(self, args: List[str]) -> None:
        self.running = False

    # ── Commands: database ───────────────────────────────────────────────────

    async def _cmd_connect(self, args: List[str]) -> None:
        outcome = await self.core.connect()
        (ui.ok if outcome.ok else ui.error)(outcome.message)

    async def _cmd_modules(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        modules = await self.core.list_modules()
        if not modules:
            ui.dim("No modules yet. Create one with /new <name>.")
            return
        ui.table(
            ["", "slug", "name", "docs", "chunks"],
            [
                ("*" if m.active else "", m.slug, m.name,
                 m.document_count, m.chunk_count)
                for m in modules
            ],
            title="modules",
        )

    async def _cmd_new_module(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        if not args:
            ui.error("Usage: /new <name>")
            return
        outcome = await self.core.create_module(" ".join(args))
        (ui.ok if outcome.ok else ui.error)(outcome.message)

    async def _cmd_use(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        if not args:
            ui.error("Usage: /use <slug>")
            return
        outcome = await self.core.set_active_module(args[0])
        (ui.ok if outcome.ok else ui.error)(outcome.message)

    async def _cmd_docs(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        try:
            docs = await self.core.list_documents()
        except RuntimeError as exc:
            ui.error(str(exc))
            return
        if not docs:
            ui.dim("No documents. Add one with /import <path.pdf>.")
            return
        ui.table(
            ["filename", "status", "pages", "chunks", "error"],
            [
                (d.filename, d.status, d.page_count or "-", d.chunk_count or "-",
                 d.error_message[:40])
                for d in docs
            ],
            title="documents",
        )

    async def _cmd_import(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        if not args:
            ui.error("Usage: /import <path.pdf>")
            return

        path = " ".join(args)
        ui.info(f"Ingesting {path}...")
        ui.dim("Extract -> parent/child chunk -> embed children -> store. "
               "Large PDFs take a while.")
        try:
            outcome = await self.core.import_pdf(path)
        except RuntimeError as exc:
            ui.error(str(exc))
            return
        (ui.ok if outcome.ok else ui.error)(outcome.message)

    # ── Commands: evaluation ─────────────────────────────────────────────────

    async def _cmd_eval(self, args: List[str]) -> None:
        if not self._require_connection():
            return
        if not args:
            ui.error("Usage: /eval <goldens.json> [configs]")
            ui.dim("configs default to baseline,fusion,agent")
            return

        import rag_eval

        configs = [
            c.strip()
            for c in (args[1] if len(args) > 1 else "baseline,fusion,agent").split(",")
            if c.strip()
        ]
        ui.info(f"Evaluating with configs: {', '.join(configs)}. "
                "This makes real API calls.")
        try:
            reports = await self.core.run_eval(args[0], configs)
        except RuntimeError as exc:
            ui.error(str(exc))
            return
        except Exception as exc:
            ui.error(f"Evaluation failed: {exc}")
            return
        rag_eval.print_report(reports)

    # ── Chat ─────────────────────────────────────────────────────────────────

    async def _cmd_chat(self, question: str) -> None:
        if not self._require_connection():
            return

        if self.core.history and not self._warned_followup:
            self._warned_followup = True
            ui.dim("Note: retrieval uses only your latest message. "
                   "History-aware rewriting is not implemented yet, so "
                   "follow-ups like 'and the dosage?' will retrieve poorly - "
                   "restate the subject.")

        turn = await self.core.ask(question)
        self._render_turn(turn)

    def _render_turn(self, turn: ChatTurn) -> None:
        if turn.error and not turn.answer:
            ui.error(turn.error)
            return

        if self.config.get("show_diagnostics"):
            ui.dim(
                f"  retrieval {turn.retrieval_s:.2f}s | "
                f"generation {turn.generation_s:.2f}s | "
                f"{len(turn.chunks)} chunks | "
                f"{ui.badges(turn.source_found, turn.graded, turn.degraded)}"
            )
            if turn.route == "complex":
                ui.dim(f"  route: {turn.route}")
                for step in turn.steps:
                    mark = "ok " if step.source_found else "-- "
                    ui.dim(f"    {mark}[{step.iteration}] {step.query[:64]} "
                           f"({step.chunk_count} chunks)")
                if turn.unresolved:
                    ui.warn("  unresolved: " + "; ".join(turn.unresolved))

        if turn.answer:
            ui.answer(turn.answer)
        if turn.error:
            ui.error(turn.error)


# Re-exported for the tests and for callers that want the slug helper.
from .core import slugify as _slugify  # noqa: E402
