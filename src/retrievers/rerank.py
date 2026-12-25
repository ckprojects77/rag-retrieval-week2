"""Deterministic local reranking of retrieval candidates.

This module uses no embedding call and no external API. It scores each
candidate with Okapi BM25 statistics computed over the candidate set itself,
using the query's search terms. Original scores and ranks stay available in
``original_score``, ``original_rank`` and ``components``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from src.retrievers.base import (
    MAX_TOP_K,
    RetrievalHit,
    validate_top_k,
)
from src.retrievers.keyword import (
    DEFAULT_B,
    DEFAULT_K1,
    tokenize,
    validate_bm25_params,
)
from src.retrievers.query import process_query


def _validate_hits(hits: Iterable[RetrievalHit]) -> list[RetrievalHit]:
    if isinstance(hits, (str, bytes, Mapping)) or not isinstance(
        hits, Iterable
    ):
        raise ValueError("hits must be a list of RetrievalHit objects.")
    candidates: list[RetrievalHit] = []
    seen: set[str] = set()
    for position, hit in enumerate(hits):
        if not isinstance(hit, RetrievalHit):
            raise ValueError(
                f"Candidate {position} must be a RetrievalHit object."
            )
        key = hit.chunk_id
        if key in seen:
            continue
        seen.add(key)
        candidates.append(hit)
    return candidates


class LocalReranker:
    """Rerank candidate hits with local BM25 scores.

    Args:
        k1: BM25 term-frequency saturation, ``0`` or greater.
        b: BM25 length normalization, between ``0`` and ``1``.

    Raises:
        ValueError: For invalid ``k1`` or ``b``.
    """

    def __init__(
        self,
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self.k1, self.b = validate_bm25_params(k1, b)

    def score_candidates(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
    ) -> list[tuple[int, float, int]]:
        """Return ``(input_position, score, matched_terms)`` for each hit."""
        info = process_query(query)
        return self._score_terms(info.search_terms, hits)

    def _score_terms(
        self,
        terms: tuple[str, ...],
        hits: Sequence[RetrievalHit],
    ) -> list[tuple[int, float, int]]:
        if not hits:
            return []

        token_lists = [tokenize(hit.text) for hit in hits]
        term_counts = [Counter(tokens) for tokens in token_lists]
        lengths = [len(tokens) for tokens in token_lists]
        total = len(hits)
        average_length = (sum(lengths) / total) if total else 0.0
        if average_length <= 0:
            average_length = 1.0

        document_frequency: dict[str, int] = {}
        for counts in term_counts:
            for term in terms:
                if counts.get(term, 0) > 0:
                    document_frequency[term] = (
                        document_frequency.get(term, 0) + 1
                    )

        idf: dict[str, float] = {}
        for term in terms:
            frequency = document_frequency.get(term, 0)
            if frequency:
                idf[term] = math.log(
                    1.0 + (total - frequency + 0.5) / (frequency + 0.5)
                )
            else:
                idf[term] = 0.0

        results: list[tuple[int, float, int]] = []
        for position, counts in enumerate(term_counts):
            length = lengths[position]
            score = 0.0
            matched = 0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency <= 0 or idf[term] <= 0:
                    continue
                matched += 1
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / average_length
                )
                if denominator <= 0:  # pragma: no cover - guarded by params
                    continue
                score += (
                    idf[term]
                    * (frequency * (self.k1 + 1.0))
                    / denominator
                )
            results.append((position, score, matched))
        return results

    def rerank(
        self,
        query: str,
        hits: Iterable[RetrievalHit],
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """Return hits ordered by local relevance and preserve old scores.

        Raises:
            ValueError: For an invalid query, result count or candidate list.
        """
        info = process_query(query)
        limit = None if top_k is None else validate_top_k(top_k, max_top_k=MAX_TOP_K)
        candidates = _validate_hits(hits)
        if not candidates:
            return []

        terms = info.search_terms
        scored = self._score_terms(terms, candidates)
        ranked = sorted(
            scored,
            key=lambda item: (
                -item[1],
                item[0],
                candidates[item[0]].chunk_id,
            ),
        )

        reranked: list[RetrievalHit] = []
        for position, score, matched in ranked:
            hit = candidates[position]
            input_rank = position + 1
            components = dict(hit.components)
            components.update(
                {
                    "rerank_score": float(score),
                    "rerank_input_score": float(hit.score),
                    "rerank_input_rank": input_rank,
                    "rerank_terms_matched": matched,
                    "rerank_query_terms": len(terms),
                }
            )
            reranked.append(
                replace(
                    hit,
                    score=float(score),
                    original_score=(
                        hit.original_score
                        if hit.original_score is not None
                        else float(hit.score)
                    ),
                    original_rank=(
                        hit.original_rank
                        if hit.original_rank is not None
                        else input_rank
                    ),
                    components=components,
                )
            )
        return reranked if limit is None else reranked[:limit]


def rerank_hits(
    query: str,
    hits: Iterable[RetrievalHit],
    top_k: int | None = None,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> list[RetrievalHit]:
    """Rerank candidate hits with the deterministic local reranker."""
    return LocalReranker(k1=k1, b=b).rerank(query, hits, top_k=top_k)


__all__ = ["LocalReranker", "rerank_hits"]
