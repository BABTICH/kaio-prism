"""
Terminal rendering helpers.

Uses ``rich`` when it is installed and falls back to plain ANSI otherwise, so
the TUI has no hard dependency beyond what PRISM itself needs. Colour is
disabled automatically when stdout is not a TTY, so piping to a file or a CI log
produces clean text.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, List, Optional, Sequence

try:
    from rich.console import Console
    from rich.table import Table

    _console: Optional["Console"] = Console()
except Exception:
    _console = None

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


class _C:
    RESET = "\033[0m" if _COLOR else ""
    DIM = "\033[2m" if _COLOR else ""
    BOLD = "\033[1m" if _COLOR else ""
    RED = "\033[31m" if _COLOR else ""
    GREEN = "\033[32m" if _COLOR else ""
    YELLOW = "\033[33m" if _COLOR else ""
    BLUE = "\033[34m" if _COLOR else ""
    CYAN = "\033[36m" if _COLOR else ""


def rule(title: str = "") -> None:
    if _console:
        _console.rule(f"[bold]{title}" if title else "")
        return
    width = 72
    if title:
        pad = max(0, width - len(title) - 4)
        print(f"{_C.DIM}-- {title} {'-' * pad}{_C.RESET}")
    else:
        print(f"{_C.DIM}{'-' * width}{_C.RESET}")


def say(text: str = "") -> None:
    print(text)


def info(text: str) -> None:
    print(f"{_C.CYAN}{text}{_C.RESET}")


def ok(text: str) -> None:
    print(f"{_C.GREEN}{text}{_C.RESET}")


def warn(text: str) -> None:
    print(f"{_C.YELLOW}! {text}{_C.RESET}")


def error(text: str) -> None:
    print(f"{_C.RED}x {text}{_C.RESET}")


def dim(text: str) -> None:
    print(f"{_C.DIM}{text}{_C.RESET}")


def answer(text: str) -> None:
    print(f"\n{_C.BOLD}{text}{_C.RESET}\n")


def table(headers: Sequence[str], rows: Iterable[Sequence[str]], title: str = "") -> None:
    rows = [[str(cell) for cell in row] for row in rows]

    if _console:
        grid = Table(title=title or None, header_style="bold")
        for header in headers:
            grid.add_column(header)
        for row in rows:
            grid.add_row(*row)
        _console.print(grid)
        return

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))

    if title:
        print(f"{_C.BOLD}{title}{_C.RESET}")
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(f"{_C.BOLD}{line}{_C.RESET}")
    print(f"{_C.DIM}{'  '.join('-' * w for w in widths)}{_C.RESET}")
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def badges(source_found: bool, graded: bool, degraded: bool) -> str:
    """Render the three honesty flags as a single status line.

    These are shown by default rather than hidden behind a verbose switch: an
    answer built on ungraded or degraded context looks identical to a good one,
    and that is exactly the confusion PRISM exists to prevent.
    """
    parts: List[str] = []
    if source_found:
        parts.append(f"{_C.GREEN}sourced{_C.RESET}")
    else:
        parts.append(f"{_C.YELLOW}NO SOURCE{_C.RESET}")
    if not graded:
        parts.append(f"{_C.YELLOW}ungraded{_C.RESET}")
    if degraded:
        parts.append(f"{_C.RED}degraded{_C.RESET}")
    return " | ".join(parts)
