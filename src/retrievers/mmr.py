"""Maximal Marginal Relevance (MMR) retrieval.

MMR selects candidates one at a time. At each step it chooses the chunk that
maximizes:

    lambda * relevance(query, chunk)
        - (1 - lambda) * max(similarity(chunk, chosen_chunk))

``lambda = 1.0`` gives pure semantic relevance. ``lambda = 0.0`` gives maximum
diversity. The relevance score comes from the semantic retriever. Pairwise
document similarity uses the vectors already stored in the ChromaDB index, so
MMR adds no extra embedding request.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.logging_utils import redact_secrets
from src.retrievers.base import (
    MAX_TOP_K,
    BaseRetriever,
    MMRRetrieverError,
    RetrievalHit,
    RetrieverResult,
    dedupe_hits,
    validate_candidate_k,
    validate_number,
    validate_query,
    validate_top_k,
)
from src.retrievers.semantic import SemanticRetriever
from src.vector_store import (
    VectorStoreError,
    get_collection,
    validate_collection_name,
    validate_filter,
)

try:  # numpy is an existing project requirement; keep a pure-Python fallback.
    import numpy as _np
except Exception:  # pragma: no cover - only when numpy is missing
    _np = None

logger = logging.getLogger(__name__)

DEFAULT_MMR_LAMBDA = 0.7
"""Default relevance weight for MMR. ``0.0`` to ``1.0`` inclusive."""

MIN_CANDIDATE_POOL = 20
"""Smallest default candidate pool for MMR selection."""

_SIMILARITY_SNAP = 1e-12
"""Cosine values this close to zero are treated as zero (float noise)."""


def validate_mmr_lambda(lambda_param: Any) -> float:
    """Return a valid MMR lambda in ``[0.0, 1.0]`` or raise ``ValueError``."""
    return validate_number(
        lambda_param,
        "lambda_param",
        minimum=0.0,
        maximum=1.0,
    )


def _normalize_vector(vector: Any) -> tuple[float, ...]:
    if isinstance(vector, (str, bytes, Mapping)):
        raise ValueError("vector must be a sequence of numbers")
    try:
        items = list(vector)
    except TypeError as exc:
        raise ValueError("vector must be a sequence of numbers") from exc
    if not items:
        raise ValueError("vector must not be empty")
    values: list[float] = []
    for item in items:
        if isinstance(item, bool):
            raise ValueError("vector values must be numbers")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError("vector values must be numbers") from exc
        if not math.isfinite(number):
            raise ValueError("vector values must be finite")
        values.append(number)
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0:
        return tuple(0.0 for _ in values)
    return tuple(value / norm for value in values)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    value = sum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, value))


class MMRRetriever(BaseRetriever):
    """Select relevant but diverse chunks with MMR.

    Args:
        embeddings: Embeddings object passed to the semantic retriever.
        index_dir: ChromaDB folder.
        collection_name: ChromaDB collection name.
        lambda_param: Relevance weight from ``0.0`` to ``1.0``.
        candidate_k: Number of semantic candidates to consider. Defaults to
            ``min(max(top_k * 4, 20), 100)``.
        min_score: Minimum cosine similarity for semantic candidates.
        max_top_k: Largest accepted result count.
        vectorstore_dir: Folder that holds ``index_metadata.json``.
        check_index_metadata: Passed to the semantic retriever.
        semantic_retriever: Optional ready-made semantic retriever.
    """

    strategy = "mmr"

    def __init__(
        self,
        embeddings=None,
        *,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        lambda_param: float = DEFAULT_MMR_LAMBDA,
        candidate_k: int | None = None,
        min_score: float = 0.0,
        max_top_k: int = MAX_TOP_K,
        vectorstore_dir: Path | str = VECTORSTORE_DIR,
        check_index_metadata: bool = True,
        semantic_retriever: SemanticRetriever | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self.collection_name = validate_collection_name(collection_name)
        self.lambda_param = validate_mmr_lambda(lambda_param)
        self.candidate_k = (
            None if candidate_k is None else validate_candidate_k(candidate_k)
        )
        self.min_score = validate_number(
            min_score,
            "min_score",
            minimum=-1.0,
            maximum=1.0,
        )
        self.max_top_k = validate_top_k(max_top_k)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.check_index_metadata = bool(check_index_metadata)
        self.semantic_retriever = semantic_retriever
        self._collection_obj = None
        self._vector_cache: dict[str, tuple[float, ...]] = {}

    # -- resources ---------------------------------------------------------

    def _semantic(self) -> SemanticRetriever:
        if self.semantic_retriever is None:
            self.semantic_retriever = SemanticRetriever(
                self.embeddings,
                index_dir=self.index_dir,
                collection_name=self.collection_name,
                min_score=self.min_score,
                vectorstore_dir=self.vectorstore_dir,
                check_index_metadata=self.check_index_metadata,
                max_top_k=self.max_top_k,
            )
        return self.semantic_retriever

    def _collection(self):
        if self._collection_obj is None:
            try:
                self._collection_obj = get_collection(
                    self.index_dir,
                    self.collection_name,
                    create=False,
                )
            except VectorStoreError as exc:
                raise MMRRetrieverError(str(exc)) from exc
            except Exception as exc:
                logger.warning(
                    "Could not open the vector index for MMR (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                raise MMRRetrieverError(
                    "The vector index could not be opened for MMR retrieval. "
                    "Rebuild it with `python indexing.py --rebuild`, then try "
                    "again."
                ) from exc
        return self._collection_obj

    def _candidate_vectors(
        self,
        chunk_ids: Sequence[str],
    ) -> list[tuple[float, ...]]:
        requested = list(dict.fromkeys(chunk_ids))
        missing = [
            chunk_id for chunk_id in requested if chunk_id not in self._vector_cache
        ]
        if missing:
            collection = self._collection()
            try:
                page = collection.get(
                    ids=missing,
                    include=["embeddings", "metadatas"],
                )
            except Exception as exc:
                logger.warning(
                    "MMR stored vector read failed (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                raise MMRRetrieverError(
                    "Could not read the stored vectors needed for MMR "
                    "retrieval. Rebuild the index with "
                    "`python indexing.py --rebuild`, then try again."
                ) from exc

            ids = list(page.get("ids") or [])
            embeddings = page.get("embeddings")
            if embeddings is None:
                embeddings = []
            metadatas = page.get("metadatas") or []
            for position, row_id in enumerate(ids):
                if position >= len(embeddings):
                    break
                vector = embeddings[position]
                if vector is None:
                    continue
                try:
                    normalized = _normalize_vector(vector)
                except ValueError as exc:
                    raise MMRRetrieverError(
                        "The index holds an invalid stored vector, so MMR "
                        "retrieval stopped. Rebuild the index with "
                        "`python indexing.py --rebuild`."
                    ) from exc
                self._vector_cache[str(row_id)] = normalized
                if position < len(metadatas) and isinstance(
                    metadatas[position], Mapping
                ):
                    stored_id = metadatas[position].get("chunk_id")
                    if stored_id:
                        self._vector_cache[str(stored_id)] = normalized

        missing_after = [
            chunk_id for chunk_id in requested if chunk_id not in self._vector_cache
        ]
        if missing_after:
            raise MMRRetrieverError(
                "Could not find a stored vector for every MMR candidate. "
                "Rebuild the index with `python indexing.py --rebuild`, then "
                "try again."
            )

        vectors = [self._vector_cache[chunk_id] for chunk_id in requested]
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise MMRRetrieverError(
                "The stored vectors for MMR have different sizes. Rebuild "
                "the index with `python indexing.py --rebuild`, then try again."
            )
        return vectors

    # -- MMR selection -----------------------------------------------------

    def _select_positions(
        self,
        candidates: Sequence[RetrievalHit],
        vectors: Sequence[tuple[float, ...]],
        *,
        limit: int,
        lam: float,
    ) -> list[tuple[int, float, float]]:
        """Return ``(candidate_index, mmr_score, redundancy)`` in order.

        Redundancy for each remaining candidate is the maximum cosine
        similarity to the already selected vectors. The value is updated
        incrementally, so each candidate pair is compared at most once.
        Tie-breaking is deterministic: higher MMR score, then higher
        relevance score, then smaller chunk ID.

        With numpy (a project requirement) the pairwise similarities use one
        matrix-vector product per selected chunk. A pure-Python fallback
        returns the same decisions when numpy is not available.
        """
        count = len(candidates)
        steps = min(limit, count)
        relevances = [float(hit.score) for hit in candidates]
        if any(not math.isfinite(value) for value in relevances):
            raise MMRRetrieverError(
                "A semantic candidate had an invalid score, so MMR "
                "retrieval stopped."
            )

        def tie_key(index: int) -> tuple[float, str]:
            return (relevances[index], candidates[index].chunk_id)

        if _np is not None:
            matrix = _np.asarray(vectors, dtype=_np.float64)
            relevance_values = _np.asarray(relevances, dtype=_np.float64)
            max_similarity = _np.zeros(count, dtype=_np.float64)
            available = _np.ones(count, dtype=bool)
            chosen: list[tuple[int, float, float]] = []
            for _ in range(steps):
                scores = lam * relevance_values - (1.0 - lam) * max_similarity
                masked = _np.where(available, scores, -_np.inf)
                best_score = float(masked.max())
                tied = [
                    int(index)
                    for index in _np.flatnonzero(
                        available & (masked == best_score)
                    )
                ]
                best_index = tied[0]
                for index in tied[1:]:
                    if (
                        relevances[index] > relevances[best_index]
                        or (
                            relevances[index] == relevances[best_index]
                            and candidates[index].chunk_id
                            < candidates[best_index].chunk_id
                        )
                    ):
                        best_index = index
                redundancy = float(max_similarity[best_index])
                chosen.append((best_index, best_score, redundancy))
                available[best_index] = False
                similarities = _np.clip(
                    matrix @ matrix[best_index], -1.0, 1.0
                )
                # Remove floating-point noise around zero so orthogonal
                # vectors compare exactly as the pure-Python dot product.
                similarities[_np.abs(similarities) < _SIMILARITY_SNAP] = 0.0
                max_similarity = _np.maximum(max_similarity, similarities)
            return chosen

        remaining = list(range(count))
        max_similarity = [0.0] * count
        chosen = []
        for _ in range(steps):
            best_position = 0
            best_index = remaining[0]
            best_mmr = -math.inf
            best_tie = (-math.inf, "")
            for position, index in enumerate(remaining):
                mmr_score = (
                    lam * relevances[index]
                    - (1.0 - lam) * max_similarity[index]
                )
                better = (
                    mmr_score > best_mmr
                    or (
                        mmr_score == best_mmr
                        and (
                            relevances[index] > best_tie[0]
                            or (
                                relevances[index] == best_tie[0]
                                and candidates[index].chunk_id < best_tie[1]
                            )
                        )
                    )
                )
                if better:
                    best_position = position
                    best_index = index
                    best_mmr = mmr_score
                    best_tie = tie_key(index)
            remaining.pop(best_position)
            chosen.append(
                (best_index, best_mmr, max_similarity[best_index])
            )
            for other in remaining:
                similarity = _dot(vectors[other], vectors[best_index])
                if similarity > max_similarity[other]:
                    max_similarity[other] = similarity
        return chosen

    # -- public API --------------------------------------------------------

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        lambda_param: float | None = None,
        candidate_k: int | None = None,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Return diverse, relevant chunks selected with MMR.

        Raises:
            ValueError: For an invalid query, result count, lambda, candidate
                count, score threshold or filter.
            InvalidFilterError: For a disallowed filter field or value.
            SemanticRetrieverError: If the index or semantic search fails.
            MMRRetrieverError: If stored vectors cannot be read.
        """
        started = time.perf_counter()
        cleaned = validate_query(query)
        limit = validate_top_k(top_k, max_top_k=self.max_top_k)
        clean_filters = validate_filter(filters)
        lam = (
            self.lambda_param
            if lambda_param is None
            else validate_mmr_lambda(lambda_param)
        )
        requested_candidates = (
            self.candidate_k
            if candidate_k is None
            else validate_candidate_k(candidate_k)
        )
        if requested_candidates is not None and requested_candidates < limit:
            raise ValueError(
                f"candidate_k ({requested_candidates}) must be top_k "
                f"({limit}) or greater."
            )
        pool_size = (
            min(max(limit * 4, MIN_CANDIDATE_POOL), MAX_TOP_K)
            if requested_candidates is None
            else requested_candidates
        )
        threshold = (
            self.min_score
            if min_score is None
            else validate_number(
                min_score,
                "min_score",
                minimum=-1.0,
                maximum=1.0,
            )
        )

        result = RetrieverResult(
            query=cleaned,
            strategy=self.strategy,
            top_k=limit,
            filters=clean_filters,
            min_score=threshold,
        )
        result.details.update(
            {
                "lambda_param": lam,
                "candidate_k": pool_size,
            }
        )

        semantic_result = self._semantic().retrieve(
            cleaned,
            top_k=pool_size,
            filters=clean_filters,
            min_score=threshold,
        )
        candidates = dedupe_hits(semantic_result.hits)
        result.candidates_seen = len(candidates)
        if not candidates:
            result.reason = (
                semantic_result.reason
                or "No chunks matched the query, so MMR has nothing to select."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        original_ranks = {
            hit.chunk_id: rank
            for rank, hit in enumerate(candidates, start=1)
        }
        vectors = self._candidate_vectors(
            [hit.chunk_id for hit in candidates]
        )
        selected_positions = self._select_positions(
            candidates,
            vectors,
            limit=limit,
            lam=lam,
        )
        selected: list[RetrievalHit] = []

        for index, best_mmr, redundancy in selected_positions:
            hit = candidates[index]
            relevance = float(hit.score)
            components = dict(hit.components)
            components.update(
                {
                    "semantic_score": relevance,
                    "semantic_rank": original_ranks[hit.chunk_id],
                    "max_similarity_to_selected": float(redundancy),
                    "mmr_score": float(best_mmr),
                    "lambda_param": lam,
                }
            )
            selected.append(
                replace(
                    hit,
                    score=float(best_mmr),
                    strategy=self.strategy,
                    original_score=relevance,
                    original_rank=original_ranks[hit.chunk_id],
                    components=components,
                )
            )

        result.hits = selected
        result.best_score = selected[0].score if selected else None
        result.details["selected_count"] = len(selected)
        result.duration_seconds = time.perf_counter() - started
        logger.debug(
            "MMR selection backend: %s",
            "numpy" if _np is not None else "pure-python",
        )
        logger.debug(
            "MMR retrieval finished (hits=%d, candidates=%d, lambda=%.2f, "
            "duration_ms=%.2f)",
            len(selected),
            result.candidates_seen,
            lam,
            result.duration_seconds * 1000,
        )
        return result


__all__ = [
    "DEFAULT_MMR_LAMBDA",
    "MIN_CANDIDATE_POOL",
    "MMRRetriever",
    "MMRRetrieverError",
    "validate_mmr_lambda",
]
