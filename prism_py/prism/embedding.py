"""Embedding clients for Kaio Prism v2.

The production path is an OpenAI-compatible ``POST {base}/embeddings`` call
with bearer auth, a pinned model and dimension check, and exponential backoff
on transient failures. ``HashEmbedder`` provides a deterministic offline
implementation for tests and demos.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Any, Protocol, Sequence

from .config import Config
from .errors import BadRequestError, ConfigError, EmbeddingError

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
EMBEDDING_ATTEMPTS = 3
EMBEDDING_TIMEOUT_SECONDS = 30.0
EMBEDDING_RETRY_BASE_SECONDS = 0.4


class Embedder(Protocol):
    """A provider that turns text batches into vectors."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed documents, verbatim."""

    async def embed_query(self, query: str) -> list[float]:
        """Embed one search query, applying any query-side instruction."""


def format_query_text(instruction: str, query: str) -> str:
    """Render the query side of an instruction-aware embedding pair."""
    cleaned = instruction.strip()
    if not cleaned:
        return query
    return f"Instruct: {cleaned}\nQuery: {query}"


def format_pgvector(vector: Sequence[float]) -> str:
    """Format a vector as a pgvector literal: ``[0.1,-0.2]``."""
    parts: list[str] = []
    for value in vector:
        text = repr(float(value))
        parts.append(text)
    return "[" + ",".join(parts) + "]"


def is_retryable_status(status: int) -> bool:
    """True for 429 and every 5xx."""
    return status == 429 or 500 <= status <= 599


def backoff_delay(attempt: int) -> float:
    """Seconds to wait before attempt number ``attempt`` (0-based)."""
    return EMBEDDING_RETRY_BASE_SECONDS * (2 ** min(attempt, 5))


def _validate_vectors(
    items: list[dict[str, Any]],
    expected_count: int,
    expected_dims: int,
    model: str,
) -> list[list[float]]:
    ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
    if len(ordered) != expected_count:
        raise EmbeddingError(
            f"Embedding count mismatch from {model}: requested {expected_count} "
            f"inputs, received {len(ordered)} vectors"
        )
    vectors: list[list[float]] = []
    for item in ordered:
        raw = item.get("embedding")
        if not isinstance(raw, list):
            raise EmbeddingError(f"Embedding from {model} has no vector")
        if len(raw) != expected_dims:
            raise EmbeddingError(
                f"Embedding dimension mismatch: {model} returned {len(raw)} dims, "
                f"expected {expected_dims} (check EMBEDDING_DIMS matches the vector column)"
            )
        vector = [float(value) for value in raw]
        if any(not math.isfinite(value) for value in vector):
            raise EmbeddingError(
                f"Embedding from {model} contains a non-finite component (NaN or infinity)"
            )
        vectors.append(vector)
    return vectors


class OpenAIEmbedder:
    """OpenAI-compatible embeddings client with retries and dimension checks."""

    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client

    def _require_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - httpx is a dependency
            raise EmbeddingError("httpx is required for OpenAI-compatible embeddings") from exc
        self._client = httpx.AsyncClient(timeout=self.config.embedding_timeout_seconds)
        return self._client

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents verbatim."""
        if not texts:
            return []
        if not self.config.openrouter_api_key.strip():
            raise ConfigError(
                "OPENROUTER_API_KEY is required in embedding mode 'openai'; "
                "set EMBEDDING_MODE=hash for deterministic offline embeddings"
            )
        if not self.config.embedding_model.strip():
            raise ConfigError("EMBEDDING_MODEL is empty; refusing to embed")

        body = {
            "model": self.config.embedding_model.strip(),
            "input": list(texts),
            "dimensions": self.config.embedding_dims,
        }
        headers = {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "HTTP-Referer": self.config.provider_http_referer,
            "X-Title": self.config.provider_title,
        }
        client = self._require_client()
        attempts = max(1, self.config.embedding_retries)
        last_error: Exception | None = None

        for attempt in range(attempts):
            if attempt:
                await asyncio.sleep(
                    self.config.embedding_retry_base_seconds * (2 ** min(attempt - 1, 5))
                )
            try:
                response = await client.post(
                    self.config.embeddings_url,
                    json=body,
                    headers=headers,
                    timeout=self.config.embedding_timeout_seconds,
                )
            except Exception as exc:  # transport failures are retryable
                last_error = EmbeddingError(f"Failed to connect to embeddings provider: {exc}")
                continue

            status = int(response.status_code)
            if status < 200 or status >= 300:
                text = getattr(response, "text", "")
                error = EmbeddingError(f"Embedding provider error ({status}): {text[:500]}")
                if is_retryable_status(status):
                    last_error = error
                    continue
                raise error

            try:
                payload = response.json()
            except Exception as exc:
                raise EmbeddingError(f"Failed to parse embedding response: {exc}") from exc
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list):
                raise EmbeddingError("Embedding response has no data array")
            try:
                return _validate_vectors(
                    data,
                    len(texts),
                    self.config.embedding_dims,
                    self.config.embedding_model,
                )
            except EmbeddingError:
                raise

        raise last_error or EmbeddingError("Embedding provider failed after every retry")

    async def embed_query(self, query: str) -> list[float]:
        """Embed a query with the configured instruction prefix."""
        stripped = query.strip()
        if not stripped:
            raise BadRequestError("Cannot embed an empty query")
        rendered = format_query_text(self.config.embedding_query_instruction, stripped)
        vectors = await self.embed_documents([rendered])
        if not vectors:
            raise EmbeddingError("No embedding returned for query")
        return vectors[0]


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class HashEmbedder:
    """Deterministic hashing embedder used by tests and offline demos."""

    def __init__(self, dims: int = 1024, model: str = "prism/hash-embedder") -> None:
        self.dims = max(1, int(dims))
        self.model = model

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        tokens = _TOKEN_RE.findall(text.casefold())
        if not tokens:
            tokens = [text.strip() or "empty"]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0)
            vector[index] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed documents deterministically."""
        return [self._embed(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """Embed one query deterministically."""
        stripped = query.strip()
        if not stripped:
            raise BadRequestError("Cannot embed an empty query")
        return self._embed(stripped)


def build_embedder(config: Config) -> Embedder:
    """Select the embedder named by ``EMBEDDING_MODE``."""
    if config.embedding_mode == "hash":
        return HashEmbedder(config.embedding_dims)
    if config.embedding_mode == "openai":
        return OpenAIEmbedder(config)
    raise ConfigError(
        f"Unknown EMBEDDING_MODE {config.embedding_mode!r}; use 'openai' or 'hash'"
    )


__all__ = [
    "Embedder",
    "OpenAIEmbedder",
    "HashEmbedder",
    "build_embedder",
    "format_query_text",
    "format_pgvector",
    "is_retryable_status",
    "backoff_delay",
    "_validate_vectors",
]
