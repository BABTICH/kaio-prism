from __future__ import annotations

import asyncio

import pytest

from prism.config import Config
from prism.embedding import (
    HashEmbedder,
    OpenAIEmbedder,
    backoff_delay,
    format_pgvector,
    format_query_text,
    is_retryable_status,
)
from prism.errors import ConfigError


def test_query_instruction_is_applied_only_to_queries() -> None:
    assert format_query_text("retrieve passages", "anatomie") == (
        "Instruct: retrieve passages\nQuery: anatomie"
    )
    assert format_query_text("", "anatomie") == "anatomie"
    assert format_query_text("   ", "anatomie") == "anatomie"


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    embedder = HashEmbedder(dims=64)
    first = asyncio.run(embedder.embed_documents(["ventricule gauche"]))[0]
    second = asyncio.run(embedder.embed_query("ventricule gauche"))
    assert len(first) == 64
    assert first == second
    assert any(value != 0.0 for value in first)
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9


def test_missing_api_key_raises_a_typed_error() -> None:
    embedder = OpenAIEmbedder(Config(openrouter_api_key=""))
    with pytest.raises(ConfigError):
        asyncio.run(embedder.embed_documents(["text"]))


def test_pgvector_and_retry_helpers() -> None:
    assert format_pgvector([0.5, -1.0]) == "[0.5,-1.0]"
    assert format_pgvector([]) == "[]"
    assert is_retryable_status(429)
    assert is_retryable_status(503)
    assert not is_retryable_status(400)
    assert not is_retryable_status(401)
    assert backoff_delay(0) == 0.4
    assert backoff_delay(2) == 1.6
