"""Entry point: ``python -m tui``.

Launches the full-screen Textual interface when Textual is installed, and the
command REPL otherwise. Both drive the same :class:`~tui.core.PrismCore`, so the
fallback is a change of presentation, not of capability.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from .config import Config


def _textual_available() -> bool:
    try:
        import textual  # noqa: F401

        return True
    except ImportError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tui",
        description="Console for PRISM RAG: configure, ingest, chat, evaluate.",
    )
    parser.add_argument("--config", default=None, help="path to a config JSON file")
    parser.add_argument(
        "--repl",
        action="store_true",
        help="force the command REPL instead of the full-screen interface",
    )
    parser.add_argument(
        "--log",
        default="warning",
        choices=["debug", "info", "warning", "error"],
        help="log level; 'info' shows the retrieval pipeline's own logging",
    )
    args = parser.parse_args()

    # In the full-screen UI, log records written to stderr corrupt the display.
    # Everything the user needs is already surfaced in the chat pane, so logging
    # is only wired to a stream in REPL mode.
    use_repl = args.repl or not _textual_available()
    if use_repl:
        logging.basicConfig(
            level=getattr(logging, args.log.upper()),
            format="%(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.basicConfig(level=getattr(logging, args.log.upper()), handlers=[])

    config = Config(Path(args.config) if args.config else None)

    try:
        if use_repl:
            if args.repl:
                pass
            else:
                print("textual is not installed - falling back to the command REPL.")
                print("  pip install textual rich\n")
            from .app import PrismTUI

            return asyncio.run(PrismTUI(config).run())

        from .textual_app import run as run_textual

        return run_textual(config)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
