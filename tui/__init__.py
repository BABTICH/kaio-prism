"""Interactive terminal console for PRISM RAG.

Run with ``python -m tui`` from the repository root.
"""

from .config import Config
from .app import PrismTUI

__all__ = ["Config", "PrismTUI"]
