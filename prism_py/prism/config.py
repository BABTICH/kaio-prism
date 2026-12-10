"""Immutable configuration for Kaio Prism v2.

The original backend used unprefixed names (``OPENROUTER_API_KEY``,
``EMBEDDING_MODEL``, ...). Every value also accepts a ``PRISM_`` prefixed
alias so a deployment can namespace the service without renaming its existing
environment. The prefixed alias wins when both are set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
DEFAULT_EMBEDDING_DIMS = 1024
DEFAULT_FLASH_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_PRO_MODEL = "anthropic/claude-haiku-4.5"
DEFAULT_VERIFIER_MODEL = "openai/gpt-4.1-mini"
DEFAULT_RERANK_MODEL = "cohere/rerank-5-fast"


def _lookup(env: Mapping[str, str], name: str, default: str = "") -> str:
    """Return a setting, preferring the PRISM_ alias when it is present."""
    prefixed = f"PRISM_{name}"
    for key in (prefixed, name):
        value = env.get(key)
        if value is not None and value.strip() != "":
            return value.strip()
    return default


def _lookup_raw(env: Mapping[str, str], name: str, default: str = "") -> str:
    """Return a setting even when the caller explicitly set it to empty."""
    prefixed = f"PRISM_{name}"
    for key in (prefixed, name):
        if key in env:
            return (env.get(key) or "").strip()
    return default


def _lookup_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = _lookup(env, name, "")
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _lookup_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = _lookup(env, name, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _lookup_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _lookup(env, name, "").lower()
    if raw == "":
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Config:
    """All runtime settings, frozen after construction."""

    # Storage and platform
    database_url: str = ""
    store_backend: str = "memory"
    object_store: str = "local"
    storage_root: str = ".prism-data"
    frontend_url: str = "http://localhost:5173"

    # Provider
    openrouter_api_key: str = ""
    openrouter_api_url: str = DEFAULT_BASE_URL
    provider_http_referer: str = "http://localhost:5173"
    provider_title: str = "Kaio Prism"

    # Embeddings
    embedding_mode: str = "openai"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dims: int = DEFAULT_EMBEDDING_DIMS
    embedding_query_instruction: str = ""
    embedding_timeout_seconds: float = 30.0
    embedding_retries: int = 3
    embedding_retry_base_seconds: float = 0.4

    # Reranking
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_min_score: float = 0.35
    rerank_timeout_seconds: float = 8.0
    rerank_max_candidates: int = 40
    rerank_dedicated_candidates: int = 30

    # Generation and verification
    llm_flash_model: str = DEFAULT_FLASH_MODEL
    llm_pro_model: str = DEFAULT_PRO_MODEL
    llm_verifier_model: str = DEFAULT_VERIFIER_MODEL
    generate_max_tokens: int = 1500
    generate_temperature: float = 0.1
    verify_timeout_seconds: float = 30.0
    verify_max_tokens: int = 8000
    verify_temperature: float = 0.0

    # Retrieval policy
    default_search_limit: int = 5
    max_search_limit: int = 20
    rerank_candidates: int = 28
    snippet_chars: int = 480

    # Optional R2
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_public_url: str = ""

    # API
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def base_url(self) -> str:
        """Provider base URL without a trailing slash."""
        return self.openrouter_api_url.rstrip("/")

    @property
    def chat_url(self) -> str:
        """OpenAI-compatible chat-completions endpoint."""
        return f"{self.base_url}/chat/completions"

    @property
    def embeddings_url(self) -> str:
        """OpenAI-compatible embeddings endpoint."""
        return f"{self.base_url}/embeddings"

    @property
    def rerank_url(self) -> str:
        """Dedicated rerank endpoint."""
        return f"{self.base_url}/rerank"

    def storage_path(self) -> Path:
        """Resolved local object-store root."""
        return Path(self.storage_root).expanduser().resolve()

    def with_overrides(self, **kwargs: object) -> "Config":
        """Return a copy with selected fields replaced."""
        return replace(self, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        """Build a configuration from a mapping (defaults to ``os.environ``)."""
        source: Mapping[str, str] = os.environ if env is None else env
        storage_root = _lookup(source, "STORAGE_ROOT", ".prism-data")
        frontend = _lookup(source, "FRONTEND_URL", "http://localhost:5173")
        return cls(
            database_url=_lookup(source, "DATABASE_URL"),
            store_backend=_lookup(source, "STORE_BACKEND", "memory").lower(),
            object_store=_lookup(source, "OBJECT_STORE", "local").lower(),
            storage_root=storage_root,
            frontend_url=frontend,
            openrouter_api_key=_lookup(source, "OPENROUTER_API_KEY"),
            openrouter_api_url=_lookup(source, "OPENROUTER_API_URL", DEFAULT_BASE_URL),
            provider_http_referer=_lookup(source, "PROVIDER_HTTP_REFERER", frontend),
            provider_title=_lookup(source, "PROVIDER_TITLE", "Kaio Prism"),
            embedding_mode=_lookup(source, "EMBEDDING_MODE", "openai").lower(),
            embedding_model=_lookup(source, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_dims=_lookup_int(source, "EMBEDDING_DIMS", DEFAULT_EMBEDDING_DIMS),
            embedding_query_instruction=_lookup(source, "EMBEDDING_QUERY_INSTRUCTION"),
            embedding_timeout_seconds=_lookup_float(source, "EMBEDDING_TIMEOUT_SECONDS", 30.0),
            embedding_retries=_lookup_int(source, "EMBEDDING_RETRIES", 3),
            embedding_retry_base_seconds=_lookup_float(source, "EMBEDDING_RETRY_BASE_SECONDS", 0.4),
            rerank_model=_lookup_raw(source, "RERANK_MODEL", DEFAULT_RERANK_MODEL),
            rerank_min_score=_lookup_float(source, "RERANK_MIN_SCORE", 0.35),
            rerank_timeout_seconds=_lookup_float(source, "RERANK_TIMEOUT_SECONDS", 8.0),
            rerank_max_candidates=_lookup_int(source, "RERANK_MAX_CANDIDATES", 40),
            rerank_dedicated_candidates=_lookup_int(source, "RERANK_DEDICATED_CANDIDATES", 30),
            llm_flash_model=_lookup(source, "LLM_FLASH_MODEL", DEFAULT_FLASH_MODEL),
            llm_pro_model=_lookup(source, "LLM_PRO_MODEL", DEFAULT_PRO_MODEL),
            llm_verifier_model=_lookup(source, "LLM_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL),
            generate_max_tokens=_lookup_int(source, "GENERATE_MAX_TOKENS", 1500),
            generate_temperature=_lookup_float(source, "GENERATE_TEMPERATURE", 0.1),
            verify_timeout_seconds=_lookup_float(source, "VERIFY_TIMEOUT_SECONDS", 30.0),
            verify_max_tokens=_lookup_int(source, "VERIFY_MAX_TOKENS", 8000),
            verify_temperature=_lookup_float(source, "VERIFY_TEMPERATURE", 0.0),
            default_search_limit=_lookup_int(source, "DEFAULT_SEARCH_LIMIT", 5),
            max_search_limit=_lookup_int(source, "MAX_SEARCH_LIMIT", 20),
            rerank_candidates=_lookup_int(source, "RERANK_CANDIDATES", 28),
            snippet_chars=_lookup_int(source, "SNIPPET_CHARS", 480),
            r2_account_id=_lookup(source, "R2_ACCOUNT_ID"),
            r2_access_key_id=_lookup(source, "R2_ACCESS_KEY_ID"),
            r2_secret_access_key=_lookup(source, "R2_SECRET_ACCESS_KEY"),
            r2_bucket_name=_lookup(source, "R2_BUCKET_NAME"),
            r2_public_url=_lookup(source, "R2_PUBLIC_URL"),
            api_host=_lookup(source, "API_HOST", "127.0.0.1"),
            api_port=_lookup_int(source, "API_PORT", 8000),
        )


__all__ = ["Config", "DEFAULT_BASE_URL"]
