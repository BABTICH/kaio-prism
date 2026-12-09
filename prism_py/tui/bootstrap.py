"""
Standalone runtime for the PRISM modules.

``rag_service``, ``rag_grader``, ``pdf_pipeline`` and ``rag_agent`` are written
as drop-ins for a host FastAPI application and import ``app.core.*``,
``app.models.*`` and ``app.services.*``. Those packages do not exist here.

This module synthesises them: it installs a minimal ``app`` package into
``sys.modules`` backed by the TUI's own config, Redis client and HTTP client,
then registers the real PRISM modules at the paths their imports expect. After
``install()`` the retrieval stack runs unmodified, with no host application.

The settings object is a **live proxy** over the TUI config rather than a
snapshot, so changing a model from the TUI takes effect on the next call - the
whole point of a configuration interface.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, Optional

from .config import Config

# Repository root, where the PRISM modules live, one level above this package.
_REPO_ROOT = Path(__file__).resolve().parent.parent

_installed = False


# ── Settings proxy ───────────────────────────────────────────────────────────


class _Settings:
    """Live view of the TUI config, exposing the names PRISM reads."""

    def __init__(self, config: Config) -> None:
        self._config = config

    @property
    def OPENROUTER_API_KEY(self) -> str:
        return str(self._config.get("openrouter_api_key", ""))

    @property
    def RAG_EMBED_MODEL(self) -> str:
        return str(self._config.get("embed_model", ""))

    @property
    def RAG_UTILITY_MODEL(self) -> str:
        return str(self._config.get("utility_model", ""))

    @property
    def MONGODB_URI(self) -> str:
        return str(self._config.get("mongodb_uri", ""))

    # Only referenced on the R2 deletion paths, which the TUI never reaches.
    R2_PUBLIC_URL = ""


# ── Redis ────────────────────────────────────────────────────────────────────


class _RedisHolder:
    """Lazily-built Redis client, or None when unconfigured/unavailable.

    Caching is optional throughout PRISM, so every failure here degrades to
    "no cache" rather than raising - the retrieval path already handles that.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client: Optional[Any] = None
        self._tried_url: Optional[str] = None

    def get(self) -> Optional[Any]:
        url = str(self._config.get("redis_url", "")).strip()
        if not url:
            return None
        if self._client is not None and self._tried_url == url:
            return self._client

        self._tried_url = url
        try:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(url, decode_responses=True)
        except Exception:
            self._client = None
        return self._client


# ── HTTP ─────────────────────────────────────────────────────────────────────


class _HttpHolder:
    """Shared httpx.AsyncClient, created on first use.

    PRISM's ``_get_http_client()`` is expected to return a reusable client;
    building one per call would defeat connection pooling on the grader, which
    fires one request per chunk.
    """

    def __init__(self) -> None:
        self._client: Optional[Any] = None

    def get(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


_http = _HttpHolder()


async def shutdown() -> None:
    """Close shared clients. Safe to call when nothing was opened."""
    await _http.aclose()


# ── Installation ─────────────────────────────────────────────────────────────


def _module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


def install(config: Config) -> None:
    """Synthesise the ``app`` package and register the real PRISM modules.

    Idempotent. Safe to call before the database is connected - nothing here
    touches Mongo.
    """
    global _installed
    if _installed:
        return

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    settings = _Settings(config)
    redis_holder = _RedisHolder(config)

    # ── Package skeleton ─────────────────────────────────────────────────────
    for name in ("app", "app.core", "app.models", "app.services", "app.integrations"):
        _module(name)

    _module("app.core.config").settings = settings

    core_redis = _module("app.core.redis")
    core_redis.get_redis_or_none = redis_holder.get

    # PRISM calls these with the client as the first argument.
    core_cache = _module("app.core.cache")

    async def cache_get(redis: Any, key: str) -> Optional[str]:
        try:
            return await redis.get(key)
        except Exception:
            return None

    async def cache_set(redis: Any, key: str, value: str, ttl: int) -> None:
        try:
            await redis.set(key, value, ex=ttl)
        except Exception:
            pass

    core_cache.cache_get = cache_get
    core_cache.cache_set = cache_set

    medbot = _module("app.services.medbot")
    medbot._get_http_client = _http.get

    # Storage is not used by the TUI: PDFs are read from local disk and
    # ingested from memory. These exist only so imports resolve.
    r2 = _module("app.integrations.r2")
    r2.upload_file_to_r2 = lambda data, key: f"local://{key}"
    r2.delete_files_from_r2_by_urls = lambda urls: None

    # ── Real modules, in dependency order ────────────────────────────────────
    # rag_service imports app.models.rag; rag_agent imports app.services.
    # rag_service. Registering out of order would resolve to a stub.
    for local_name, alias in (
        ("rag", "app.models.rag"),
        ("rag_grader", "app.services.rag_grader"),
        ("rag_service", "app.services.rag_service"),
        ("pdf_pipeline", "app.services.pdf_pipeline"),
        ("rag_agent", "app.services.rag_agent"),
    ):
        module = importlib.import_module(local_name)
        sys.modules[alias] = module

    _installed = True
