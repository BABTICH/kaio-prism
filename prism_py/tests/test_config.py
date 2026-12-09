from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from prism.config import Config


def test_config_reads_original_names_and_prism_aliases() -> None:
    config = Config.from_env(
        {
            "EMBEDDING_DIMS": "1024",
            "OPENROUTER_API_KEY": "original",
            "PRISM_OPENROUTER_API_KEY": "prefixed",
            "OPENROUTER_API_URL": "https://example.invalid/api/v1/",
            "LLM_VERIFIER_MODEL": "verifier/model",
            "RERANK_MODEL": "cohere/rerank-5-fast",
        }
    )
    assert config.openrouter_api_key == "prefixed"
    assert config.embedding_dims == 1024
    assert config.base_url == "https://example.invalid/api/v1"
    assert config.embeddings_url == "https://example.invalid/api/v1/embeddings"
    assert config.chat_url == "https://example.invalid/api/v1/chat/completions"
    assert config.llm_verifier_model == "verifier/model"


def test_explicit_empty_rerank_model_selects_chat_judge() -> None:
    config = Config.from_env({"RERANK_MODEL": "", "PRISM_EMBEDDING_MODE": "hash"})
    assert config.rerank_model == ""
    assert config.embedding_mode == "hash"


def test_config_is_immutable() -> None:
    config = Config()
    with pytest.raises(FrozenInstanceError):
        config.embedding_dims = 8  # type: ignore[misc]
    updated = config.with_overrides(embedding_dims=8)
    assert updated.embedding_dims == 8
    assert config.embedding_dims == 1024
