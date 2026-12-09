"""Typed errors shared by the Prism pipeline.

The API layer maps these classes to HTTP status codes. Domain code raises a
typed error instead of a bare ``Exception`` so a caller can always tell a bad
request from a provider outage.
"""

from __future__ import annotations


class PrismError(Exception):
    """Base class for every expected Prism failure."""

    status_code: int = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class BadRequestError(PrismError):
    """The caller supplied input the pipeline cannot accept."""

    status_code = 400


class NotFoundError(PrismError):
    """A requested document or trace does not exist."""

    status_code = 404


class ConfigError(PrismError):
    """Configuration is missing or inconsistent."""

    status_code = 500


class UnsupportedFormatError(BadRequestError):
    """The filename extension is not a supported RAG format."""


class EmbeddingError(PrismError):
    """The embedding provider failed or returned an invalid vector."""

    status_code = 502


class RetrievalError(PrismError):
    """The retrieval store failed in a way that must not be hidden."""

    status_code = 502


class RerankError(PrismError):
    """The reranker failed. Callers normally fall back to fusion order."""

    status_code = 502


class VerifierUnavailableError(PrismError):
    """The independent verifier could not deliver a verdict."""

    status_code = 502


class StoreError(PrismError):
    """Persistence failed."""

    status_code = 500


__all__ = [
    "PrismError",
    "BadRequestError",
    "NotFoundError",
    "ConfigError",
    "UnsupportedFormatError",
    "EmbeddingError",
    "RetrievalError",
    "RerankError",
    "VerifierUnavailableError",
    "StoreError",
]
