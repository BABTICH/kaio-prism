"""Kaio Prism v2: structure-aware retrieval and verified answers."""

from __future__ import annotations

from .config import Config
from .models import SearchResponse, SearchSource
from .service import RagService

__version__ = "2.0.0"

__all__ = ["Config", "RagService", "SearchResponse", "SearchSource", "__version__"]
