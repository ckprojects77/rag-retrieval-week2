"""Configurable Top-K similarity retrieval.

Top-K reuses :class:`src.retrievers.semantic.SemanticRetriever`. It does not
duplicate embedding, vector-store or metadata code. The default minimum score
is ``0.0`` so a request for the top 3, 5, 10 or any custom K returns the K
closest stored chunks unless a caller sets a higher threshold.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.config import DEFAULT_TOP_K
from src.retrievers.base import MAX_TOP_K, RetrieverResult, validate_top_k
from src.retrievers.semantic import SemanticRetriever

TOP_K_OPTIONS: tuple[int, ...] = (3, 5, 10)
"""Common Top-K sizes offered by the user interface."""


class TopKRetriever(SemanticRetriever):
    """Select the K nearest chunks by cosine similarity.

    Example:
        >>> retriever = TopKRetriever()
        >>> top_five = retriever.retrieve("How does Docker work?", top_k=5)
    """

    strategy = "topk"

    def __init__(
        self,
        embeddings=None,
        *,
        min_score: float | None = 0.0,
        max_top_k: int = MAX_TOP_K,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            embeddings,
            min_score=min_score,
            max_top_k=max_top_k,
            **kwargs,
        )

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Return at most ``top_k`` unique chunks, closest first."""
        # Validate here so an invalid K fails before any database access.
        validate_top_k(top_k, max_top_k=self.max_top_k)
        return super().retrieve(
            query,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
        )


__all__ = ["TOP_K_OPTIONS", "TopKRetriever"]
