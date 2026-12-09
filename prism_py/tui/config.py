"""
Configuration store for the PRISM TUI.

Lives in the user's home directory, not the repository, so an API key cannot be
committed by accident. Override the location with ``PRISM_CONFIG``.

Every model id is a setting, matching the rest of the package - nothing here
picks a model on the user's behalf.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional


DEFAULT_PATH = Path.home() / ".prism" / "config.json"


class Field(NamedTuple):
    key: str
    label: str
    help: str
    secret: bool = False
    required: bool = False


# Ordered for display in `/config`.
FIELDS: List[Field] = [
    Field("openrouter_api_key", "OpenRouter API key",
          "Used for embeddings, grading and chat.", secret=True, required=True),
    Field("mongodb_uri", "MongoDB URI",
          "Atlas connection string, or a local mongodb:// URI.", required=True),
    Field("mongodb_db", "MongoDB database", "Database name."),
    Field("redis_url", "Redis URL",
          "Optional. Enables retrieval caching; omit to run without it."),
    Field("embed_model", "Embedding model",
          "OpenRouter embedding model id. Ingest and query must agree - "
          "changing it invalidates the corpus.", required=True),
    Field("utility_model", "Utility model",
          "Instruct model for the relevance grader, query expansion and agent "
          "routing. Runs once per chunk, so prefer a cheap one.", required=True),
    Field("chat_model", "Chat model",
          "Model that writes the final answer from retrieved context.",
          required=True),
]

_DEFAULTS: Dict[str, Any] = {
    "openrouter_api_key": "",
    "mongodb_uri": "",
    "mongodb_db": "medcore",
    "redis_url": "",
    "embed_model": "",
    "utility_model": "",
    "chat_model": "",
    # Retrieval behaviour, adjustable at runtime from the TUI.
    "top_k": 5,
    "n_variants": 1,
    "mode": "simple",          # "simple" -> retrieve_context, "agent" -> answer_query
    "show_diagnostics": True,
    "active_module": "",       # slug of the module chat is scoped to
}

_INT_KEYS = {"top_k", "n_variants"}
_BOOL_KEYS = {"show_diagnostics"}


class Config:
    """Mutable, JSON-backed settings with typed coercion on write."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or Path(os.environ.get("PRISM_CONFIG", DEFAULT_PATH))
        self.data: Dict[str, Any] = dict(_DEFAULTS)
        self.load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            # A corrupt config must not prevent startup - the TUI can rewrite it.
            return
        if isinstance(stored, dict):
            self.data.update({k: v for k, v in stored.items() if k in _DEFAULTS})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        # The file holds an API key. Make it owner-only where the OS supports it;
        # on Windows this is a no-op and the home directory ACL is the guard.
        try:
            self.path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        except Exception:
            pass

    # ── Access ───────────────────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, raw: str) -> Any:
        """Coerce and store *raw*. Raises KeyError/ValueError on bad input."""
        if key not in _DEFAULTS:
            raise KeyError(key)

        value: Any = raw.strip()
        if key in _INT_KEYS:
            value = int(value)
            if value < 1:
                raise ValueError(f"{key} must be >= 1")
        elif key in _BOOL_KEYS:
            value = value.lower() in {"1", "true", "yes", "on"}
        elif key == "mode":
            if value not in {"simple", "agent"}:
                raise ValueError("mode must be 'simple' or 'agent'")

        self.data[key] = value
        self.save()
        return value

    def missing_required(self) -> List[Field]:
        """Required fields that are still empty."""
        return [f for f in FIELDS if f.required and not str(self.get(f.key, "")).strip()]

    def keys(self) -> List[str]:
        return list(_DEFAULTS)


def mask(value: str) -> str:
    """Render a secret for display without disclosing it."""
    if not value:
        return "(unset)"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * 8}{value[-4:]}"
