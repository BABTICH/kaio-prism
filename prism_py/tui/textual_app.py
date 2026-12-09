"""
Full-screen Textual interface for PRISM RAG.

Three panes over the same :class:`~tui.core.PrismCore` the REPL uses: Chat,
Library (modules and documents), and Config.

Every database and network operation runs in a Textual worker rather than
directly in the event handler. Ingesting a PDF embeds hundreds of chunks and an
agent-mode question can make half a dozen API calls; awaiting either inline
would freeze the interface for the duration, which in a full-screen app is
indistinguishable from a crash.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Static,
    TabbedContent,
    TabPane,
)

# Renamed in Textual 0.32; support both so the app is not pinned to one release.
try:  # pragma: no cover - import shim
    from textual.widgets import RichLog
except ImportError:  # pragma: no cover
    from textual.widgets import TextLog as RichLog  # type: ignore

from .config import Config, FIELDS, mask
from .core import ChatTurn, PrismCore

logger = logging.getLogger(__name__)


class PrismApp(App):
    """Full-screen console for PRISM."""

    TITLE = "PRISM RAG"

    CSS = """
    Screen { layout: vertical; }
    #status {
        height: 1;
        background: $panel;
        color: $text-muted;
        padding: 0 1;
    }
    #chat-log { height: 1fr; border: solid $primary-darken-2; padding: 0 1; }
    #chat-input { dock: bottom; }
    .pane-row { height: auto; padding: 1 0; }
    .pane-row Input { width: 1fr; }
    .pane-row Button { width: auto; margin-left: 1; }
    .section-label { color: $text-muted; padding: 1 0 0 0; }
    DataTable { height: 1fr; }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("f5", "connect", "Connect"),
        ("ctrl+r", "refresh", "Refresh"),
        ("ctrl+l", "clear_chat", "Clear chat"),
    ]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.core = PrismCore(config)
        self._warned_followup = False

    # ── Layout ───────────────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("starting...", id="status")

        with TabbedContent(initial="chat"):
            with TabPane("Chat", id="chat"):
                yield RichLog(id="chat-log", markup=True, wrap=True)
                yield Input(placeholder="Ask a question...", id="chat-input")

            with TabPane("Library", id="library"):
                with Horizontal(classes="pane-row"):
                    yield Input(placeholder="New module name", id="module-name")
                    yield Button("Create", id="create-module", variant="primary")
                yield Static("Modules - select a row to make it active",
                             classes="section-label")
                yield DataTable(id="modules-table", cursor_type="row")
                with Horizontal(classes="pane-row"):
                    yield Input(placeholder="Path to a .pdf", id="import-path")
                    yield Button("Import", id="import-pdf", variant="primary")
                yield Static("Documents in the active module",
                             classes="section-label")
                yield DataTable(id="docs-table", cursor_type="row")

            with TabPane("Config", id="config"):
                yield DataTable(id="config-table", cursor_type="row")
                with Horizontal(classes="pane-row"):
                    yield Input(placeholder="<key> <value>", id="config-input")
                    yield Button("Set", id="set-config", variant="primary")

        yield Footer()

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def on_mount(self) -> None:
        self.query_one("#modules-table", DataTable).add_columns(
            "", "slug", "name", "docs", "chunks"
        )
        self.query_one("#docs-table", DataTable).add_columns(
            "filename", "status", "pages", "chunks", "error"
        )
        self.query_one("#config-table", DataTable).add_columns(
            "key", "value", "description"
        )

        self._refresh_config_table()
        self._update_status()

        log = self.query_one("#chat-log", RichLog)
        log.write("[bold]PRISM RAG[/bold]")
        log.write("[dim]Ask a question below. F5 connects, Ctrl+R refreshes.[/dim]")

        loaded = self.core.install()
        if not loaded.ok:
            # Dependencies are missing. Config is still editable, so stay alive
            # and say what is wrong rather than dying during startup.
            log.write(f"[red]{loaded.message}[/red]")
            return

        missing = self.config.missing_required()
        if missing:
            log.write(
                "[yellow]Configuration incomplete: "
                + ", ".join(f.key for f in missing)
                + ". Set them on the Config tab.[/yellow]"
            )
            self.query_one(TabbedContent).active = "config"
        else:
            self.action_connect()

    async def on_unmount(self) -> None:
        await self.core.shutdown()

    # ── Status ───────────────────────────────────────────────────────────────

    def _update_status(self) -> None:
        module = self.config.get("active_module") or "no module"
        state = "[green]connected[/green]" if self.core.connected else "[red]offline[/red]"
        fusion = int(self.config.get("n_variants", 1))
        parts = [
            state,
            f"module: {module}",
            f"mode: {self.config.get('mode')}",
            f"top_k: {self.config.get('top_k')}",
        ]
        if fusion > 1:
            parts.append(f"fusion: {fusion}")
        self.query_one("#status", Static).update("  |  ".join(parts))

    def _log(self, markup: str) -> None:
        self.query_one("#chat-log", RichLog).write(markup)

    # ── Actions ──────────────────────────────────────────────────────────────

    def action_connect(self) -> None:
        self._do_connect()

    def action_refresh(self) -> None:
        self._refresh_config_table()
        self._update_status()
        if self.core.connected:
            self._do_refresh_tables()

    def action_clear_chat(self) -> None:
        self.core.history.clear()
        self.query_one("#chat-log", RichLog).clear()
        self._log("[dim]Conversation cleared.[/dim]")

    # ── Workers ──────────────────────────────────────────────────────────────

    @work(exclusive=True, group="connect")
    async def _do_connect(self) -> None:
        self._log("[dim]Connecting...[/dim]")
        outcome = await self.core.connect()
        self._log(
            f"[green]{outcome.message}[/green]" if outcome.ok
            else f"[red]{outcome.message}[/red]"
        )
        self._update_status()
        if outcome.ok:
            self._do_refresh_tables()

    @work(exclusive=True, group="tables")
    async def _do_refresh_tables(self) -> None:
        modules_table = self.query_one("#modules-table", DataTable)
        try:
            modules = await self.core.list_modules()
        except Exception as exc:
            self._log(f"[red]Could not list modules: {exc}[/red]")
            return

        modules_table.clear()
        for row in modules:
            modules_table.add_row(
                "*" if row.active else "",
                row.slug,
                row.name,
                str(row.document_count),
                str(row.chunk_count),
                key=row.slug,
            )

        docs_table = self.query_one("#docs-table", DataTable)
        docs_table.clear()
        try:
            documents = await self.core.list_documents()
        except RuntimeError:
            # No active module yet - an empty document table is the right answer.
            return
        except Exception as exc:
            self._log(f"[red]Could not list documents: {exc}[/red]")
            return

        for doc in documents:
            docs_table.add_row(
                doc.filename,
                doc.status,
                str(doc.page_count or "-"),
                str(doc.chunk_count or "-"),
                doc.error_message[:40],
            )

    @work(exclusive=True, group="mutate")
    async def _do_create_module(self, name: str) -> None:
        outcome = await self.core.create_module(name)
        self._log(
            f"[green]{outcome.message}[/green]" if outcome.ok
            else f"[red]{outcome.message}[/red]"
        )
        if outcome.ok:
            self.query_one("#module-name", Input).value = ""
            self._update_status()
            self._do_refresh_tables()

    @work(exclusive=True, group="mutate")
    async def _do_set_active(self, slug: str) -> None:
        outcome = await self.core.set_active_module(slug)
        if outcome.ok:
            self._update_status()
            self._do_refresh_tables()
        else:
            self._log(f"[red]{outcome.message}[/red]")

    @work(exclusive=True, group="import")
    async def _do_import(self, path: str) -> None:
        self._log(f"[dim]Ingesting {path} - extract, chunk, embed, store...[/dim]")
        try:
            outcome = await self.core.import_pdf(path)
        except RuntimeError as exc:
            self._log(f"[red]{exc}[/red]")
            return
        except Exception as exc:
            self._log(f"[red]Import failed: {exc}[/red]")
            return

        self._log(
            f"[green]{outcome.message}[/green]" if outcome.ok
            else f"[red]{outcome.message}[/red]"
        )
        if outcome.ok:
            self.query_one("#import-path", Input).value = ""
        self._do_refresh_tables()

    @work(exclusive=True, group="chat")
    async def _do_ask(self, question: str) -> None:
        turn = await self.core.ask(question)
        self._render_turn(turn)

    # ── Rendering ────────────────────────────────────────────────────────────

    def _render_turn(self, turn: ChatTurn) -> None:
        log = self.query_one("#chat-log", RichLog)

        if turn.error and not turn.answer:
            log.write(f"[red]{turn.error}[/red]")
            return

        flags: List[str] = []
        if turn.source_found:
            flags.append("[green]sourced[/green]")
        else:
            flags.append("[yellow]NO SOURCE[/yellow]")
        if not turn.graded:
            flags.append("[yellow]ungraded[/yellow]")
        if turn.degraded:
            flags.append("[red]degraded[/red]")

        if self.config.get("show_diagnostics"):
            log.write(
                f"[dim]retrieval {turn.retrieval_s:.2f}s | "
                f"generation {turn.generation_s:.2f}s | "
                f"{len(turn.chunks)} chunks | " + " ".join(flags) + "[/dim]"
            )
            if turn.route == "complex":
                log.write(f"[dim]route: {turn.route}[/dim]")
                for step in turn.steps:
                    mark = "[green]ok[/green]" if step.source_found else "[yellow]--[/yellow]"
                    log.write(
                        f"[dim]  {mark} [{step.iteration}] {step.query[:70]} "
                        f"({step.chunk_count} chunks)[/dim]"
                    )
                if turn.unresolved:
                    log.write(
                        "[yellow]  unresolved: "
                        + "; ".join(turn.unresolved)
                        + "[/yellow]"
                    )

        if turn.answer:
            log.write(turn.answer)
        if turn.error:
            log.write(f"[red]{turn.error}[/red]")
        log.write("")

    def _refresh_config_table(self) -> None:
        table = self.query_one("#config-table", DataTable)
        table.clear()

        for field in FIELDS:
            value = str(self.config.get(field.key, ""))
            shown = mask(value) if field.secret else (value or "(unset)")
            table.add_row(field.key, shown, field.help[:60])

        for key in ("top_k", "n_variants", "mode", "show_diagnostics"):
            table.add_row(key, str(self.config.get(key)), "")

    # ── Events ───────────────────────────────────────────────────────────────

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        value = event.value.strip()
        if not value:
            return

        if event.input.id == "chat-input":
            event.input.value = ""
            if not self.core.connected:
                self._log("[red]Not connected. Press F5.[/red]")
                return
            self._log(f"[bold cyan]> {value}[/bold cyan]")
            if self.core.history and not self._warned_followup:
                self._warned_followup = True
                self._log(
                    "[dim]Note: retrieval uses only your latest message. "
                    "History-aware rewriting is not implemented, so follow-ups "
                    "that rely on the previous turn will retrieve poorly.[/dim]"
                )
            self._do_ask(value)

        elif event.input.id == "module-name":
            self._guarded(lambda: self._do_create_module(value))

        elif event.input.id == "import-path":
            self._guarded(lambda: self._do_import(value))

        elif event.input.id == "config-input":
            self._apply_config(value)
            event.input.value = ""

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "create-module":
            name = self.query_one("#module-name", Input).value.strip()
            if name:
                self._guarded(lambda: self._do_create_module(name))

        elif event.button.id == "import-pdf":
            path = self.query_one("#import-path", Input).value.strip()
            if path:
                self._guarded(lambda: self._do_import(path))

        elif event.button.id == "set-config":
            entry = self.query_one("#config-input", Input)
            self._apply_config(entry.value.strip())
            entry.value = ""

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "modules-table":
            return
        slug = event.row_key.value if event.row_key else None
        if slug:
            self._do_set_active(str(slug))

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _guarded(self, action: Any) -> None:
        """Run *action* only when connected, reporting the reason if not."""
        if not self.core.connected:
            self._log("[red]Not connected. Press F5.[/red]")
            return
        action()

    def _apply_config(self, entry: str) -> None:
        parts = entry.split(None, 1)
        if len(parts) != 2:
            self._log("[red]Use: <key> <value>[/red]")
            return

        key, raw = parts
        try:
            value = self.config.set(key, raw)
        except KeyError:
            self._log(f"[red]Unknown key '{key}'.[/red]")
            return
        except ValueError as exc:
            self._log(f"[red]{exc}[/red]")
            return

        secret = any(f.key == key and f.secret for f in FIELDS)
        self._log(f"[green]{key} = {mask(str(value)) if secret else value}[/green]")
        self._refresh_config_table()
        self._update_status()

        if key in {"mongodb_uri", "mongodb_db"} and self.core.connected:
            self._log("[dim]Press F5 to reconnect with the new database settings.[/dim]")


def run(config: Config) -> int:
    PrismApp(config).run()
    return 0
