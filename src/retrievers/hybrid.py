"""Hybrid retrieval with BM25 keyword search and semantic search.

Results are merged with weighted Reciprocal Rank Fusion (RRF):

    score(chunk) = sum over retrievers r of
        weight(r) / (rrf_k + rank_r(chunk))

``rank_r`` starts at 1. A chunk that one retriever does not return gets no
contribution from that retriever. Chunks are merged by their stable
``chunk_id``, so duplicates become one hit with both ranks and scores kept in
``components``.

When one retriever fails, the default behaviour is to raise
:class:`HybridRetrieverError`. With ``allow_partial=True`` the healthy
retriever still returns results, and the result is marked ``partial=True``
with a safe warning in ``warnings`` and ``details["failed_strategies"]``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.logging_utils import redact_secrets
from src.retrievers.base import (
    MAX_TOP_K,
    BaseRetriever,
    HybridRetrieverError,
    RetrievalHit,
    RetrieverResult,
    validate_candidate_k,
    validate_number,
    validate_query,
    validate_top_k,
)
from src.retrievers.keyword import BM25Retriever
from src.retrievers.semantic import SemanticRetriever
from src.vector_store import (
    validate_collection_name,
    validate_filter,
)

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60.0
"""Standard RRF constant that reduces the gap between top ranks."""

DEFAULT_KEYWORD_WEIGHT = 1.0
DEFAULT_SEMANTIC_WEIGHT = 1.0
MIN_CANDIDATE_POOL = 20


def validate_rrf_k(rrf_k: Any) -> float:
    """Return a finite RRF constant of ``0`` or greater, or raise."""
    return validate_number(rrf_k, "rrf_k", minimum=0.0)


def validate_weights(
    keyword_weight: Any,
    semantic_weight: Any,
) -> tuple[float, float]:
    """Validate both RRF weights. They cannot both be zero."""
    keyword = validate_number(
        keyword_weight, "keyword_weight", minimum=0.0
    )
    semantic = validate_number(
        semantic_weight, "semantic_weight", minimum=0.0
    )
    if keyword <= 0.0 and semantic <= 0.0:
        raise ValueError(
            "keyword_weight and semantic_weight cannot both be 0. "
            "Set at least one weight above 0."
        )
    return keyword, semantic


def rrf_score(
    rank: int,
    rrf_k: float = DEFAULT_RRF_K,
    weight: float = 1.0,
) -> float:
    """Return one weighted RRF contribution ``weight / (rrf_k + rank)``."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a whole number from 1 or greater.")
    k_value = validate_rrf_k(rrf_k)
    weight_value = validate_number(weight, "weight", minimum=0.0)
    return weight_value / (k_value + rank)


def _validate_allow_partial(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("allow_partial must be True or False.")
    return value


def _combined_hit_fields(
    hits: Sequence[RetrievalHit],
) -> tuple[RetrievalHit, dict[str, Any], dict[str, Any]]:
    base = hits[0]
    metadata: dict[str, Any] = {}
    for hit in reversed(hits):
        metadata.update(dict(hit.metadata))

    def first_text(name: str) -> str:
        for hit in hits:
            value = getattr(hit, name, "")
            if value:
                return value
        return ""

    def first_value(name: str, default: Any) -> Any:
        for hit in hits:
            value = getattr(hit, name, None)
            if value not in (None, ""):
                return value
        return default

    fields = {
        "text": first_text("text"),
        "source": first_text("source"),
        "source_path": first_text("source_path"),
        "heading_path": first_text("heading_path"),
        "category": first_text("category"),
        "chunk_index": first_value("chunk_index", None),
        "page": first_value("page", None),
        "distance": first_value("distance", None),
    }
    return base, metadata, fields


class HybridRetriever(BaseRetriever):
    """Combine BM25 and semantic retrieval with weighted RRF.

    Args:
        keyword_retriever: Optional ready-made BM25 retriever.
        semantic_retriever: Optional ready-made semantic retriever.
        chunks: Chunk records for the default BM25 retriever.
        chunks_path: JSONL chunks file for the default BM25 retriever.
        embeddings: Embeddings object for the default semantic retriever.
        index_dir: ChromaDB folder.
        collection_name: ChromaDB collection name.
        vectorstore_dir: Folder that holds ``index_metadata.json``.
        check_index_metadata: Passed to the semantic retriever.
        keyword_weight: RRF weight for BM25, ``0`` or greater.
        semantic_weight: RRF weight for semantic search, ``0`` or greater.
        rrf_k: RRF constant, ``0`` or greater.
        candidate_k: Candidates per retriever before fusion. Defaults to
            ``min(max(top_k * 4, 20), 100)``.
        min_score: Minimum cosine similarity for semantic candidates.
        allow_partial: Return results from the healthy retriever when one
            retriever fails, with an explicit warning. Default ``False``.
        max_top_k: Largest accepted result count.
    """

    strategy = "hybrid"

    def __init__(
        self,
        keyword_retriever=None,
        semantic_retriever=None,
        *,
        chunks: Sequence[Mapping[str, Any]] | None = None,
        chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
        embeddings=None,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        vectorstore_dir: Path | str = VECTORSTORE_DIR,
        check_index_metadata: bool = True,
        keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        rrf_k: float = DEFAULT_RRF_K,
        candidate_k: int | None = None,
        min_score: float = 0.0,
        allow_partial: bool = False,
        max_top_k: int = MAX_TOP_K,
    ) -> None:
        self.keyword_weight, self.semantic_weight = validate_weights(
            keyword_weight, semantic_weight
        )
        self.rrf_k = validate_rrf_k(rrf_k)
        self.candidate_k = (
            None if candidate_k is None else validate_candidate_k(candidate_k)
        )
        self.min_score = validate_number(
            min_score,
            "min_score",
            minimum=-1.0,
            maximum=1.0,
        )
        self.allow_partial = _validate_allow_partial(allow_partial)
        self.max_top_k = validate_top_k(max_top_k)
        self.collection_name = validate_collection_name(collection_name)
        self.chunks_path = Path(chunks_path)
        self._chunks = chunks
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.check_index_metadata = bool(check_index_metadata)
        self._keyword_retriever = keyword_retriever
        self._semantic_retriever = semantic_retriever

    # -- resources ---------------------------------------------------------

    def _keyword(self):
        if self._keyword_retriever is None:
            self._keyword_retriever = BM25Retriever(
                chunks=self._chunks,
                chunks_path=self.chunks_path,
                max_top_k=self.max_top_k,
            )
        return self._keyword_retriever

    def _semantic(self):
        if self._semantic_retriever is None:
            self._semantic_retriever = SemanticRetriever(
                self.embeddings,
                index_dir=self.index_dir,
                collection_name=self.collection_name,
                min_score=self.min_score,
                vectorstore_dir=self.vectorstore_dir,
                check_index_metadata=self.check_index_metadata,
                max_top_k=self.max_top_k,
            )
        return self._semantic_retriever

    # -- public API --------------------------------------------------------

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        keyword_weight: float | None = None,
        semantic_weight: float | None = None,
        rrf_k: float | None = None,
        candidate_k: int | None = None,
        allow_partial: bool | None = None,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Run both retrievers and merge their results with weighted RRF.

        Raises:
            ValueError: For invalid query, result count, weights, RRF
                constant, candidate count, score threshold, flag or filter.
            HybridRetrieverError: When a retriever fails and partial results
                are not allowed.
        """
        started = time.perf_counter()
        cleaned = validate_query(query)
        limit = validate_top_k(top_k, max_top_k=self.max_top_k)
        clean_filters = validate_filter(filters)
        kw_weight, sem_weight = validate_weights(
            self.keyword_weight if keyword_weight is None else keyword_weight,
            self.semantic_weight if semantic_weight is None else semantic_weight,
        )
        k_value = self.rrf_k if rrf_k is None else validate_rrf_k(rrf_k)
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
        partial_allowed = _validate_allow_partial(
            self.allow_partial if allow_partial is None else allow_partial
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
                "keyword_weight": kw_weight,
                "semantic_weight": sem_weight,
                "rrf_k": k_value,
                "candidate_k": pool_size,
                "allow_partial": partial_allowed,
                "failed_strategies": [],
            }
        )

        active: list[str] = []
        if kw_weight > 0.0:
            active.append("keyword")
        if sem_weight > 0.0:
            active.append("semantic")

        component_results: dict[str, RetrieverResult] = {}
        failures: dict[str, tuple[Exception, str]] = {}
        for name in active:
            try:
                retriever = (
                    self._keyword()
                    if name == "keyword"
                    else self._semantic()
                )
                if name == "keyword":
                    component = retriever.retrieve(
                        cleaned,
                        top_k=pool_size,
                        filters=clean_filters,
                    )
                else:
                    component = retriever.retrieve(
                        cleaned,
                        top_k=pool_size,
                        filters=clean_filters,
                        min_score=threshold,
                    )
                if not isinstance(component, RetrieverResult):
                    raise TypeError(
                        f"The {name} retriever returned an unexpected result."
                    )
            except Exception as exc:
                safe = (
                    redact_secrets(str(exc)).strip()[:300]
                    or type(exc).__name__
                )
                if not safe.endswith((".", "!", "?")):
                    safe += "."
                logger.warning(
                    "Hybrid %s retrieval failed (%s): %s",
                    name,
                    type(exc).__name__,
                    safe,
                )
                failures[name] = (exc, safe)
                if not partial_allowed:
                    raise HybridRetrieverError(
                        f"The {name} retriever failed in hybrid retrieval: "
                        f"{safe} Hybrid retrieval stopped. Set "
                        "allow_partial=True to use the other retriever."
                    ) from exc
            else:
                component_results[name] = component

        if failures and not component_results:
            parts = "; ".join(
                f"{name}: {text}" for name, (_, text) in failures.items()
            )
            first_exc = next(iter(failures.values()))[0]
            raise HybridRetrieverError(
                "All active retrievers failed in hybrid retrieval "
                f"({parts})."
            ) from first_exc

        if failures:
            result.partial = True
            result.warnings = [
                f"The {name} retriever failed: {text} Results use only the "
                "remaining retriever."
                for name, (_, text) in failures.items()
            ]
            result.details["failed_strategies"] = sorted(failures)

        merged: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        duplicates_removed = 0
        for name in ("keyword", "semantic"):
            component = component_results.get(name)
            if component is None:
                continue
            seen_in_component: set[str] = set()
            for rank, hit in enumerate(component.hits, start=1):
                if not isinstance(hit, RetrievalHit):
                    raise HybridRetrieverError(
                        f"The {name} retriever returned an invalid hit, so "
                        "hybrid retrieval cannot merge results safely."
                    )
                chunk_id = hit.chunk_id.strip() if isinstance(
                    hit.chunk_id, str
                ) else ""
                if not chunk_id:
                    raise HybridRetrieverError(
                        f"The {name} retriever returned a hit without a "
                        "chunk_id, so hybrid retrieval cannot merge results "
                        "safely."
                    )
                if chunk_id in seen_in_component:
                    duplicates_removed += 1
                    continue
                seen_in_component.add(chunk_id)
                if chunk_id not in merged:
                    order.append(chunk_id)
                    merged[chunk_id] = {
                        "keyword": None,
                        "semantic": None,
                    }
                merged[chunk_id][name] = (rank, hit)

        fused_hits: list[RetrievalHit] = []
        for chunk_id in order:
            entry = merged[chunk_id]
            keyword_part = entry["keyword"]
            semantic_part = entry["semantic"]
            keyword_rank = keyword_part[0] if keyword_part else None
            semantic_rank = semantic_part[0] if semantic_part else None
            keyword_score = (
                float(keyword_part[1].score) if keyword_part else None
            )
            semantic_score = (
                float(semantic_part[1].score) if semantic_part else None
            )
            keyword_contribution = (
                rrf_score(keyword_rank, k_value, kw_weight)
                if keyword_rank is not None
                else 0.0
            )
            semantic_contribution = (
                rrf_score(semantic_rank, k_value, sem_weight)
                if semantic_rank is not None
                else 0.0
            )
            fused_score = keyword_contribution + semantic_contribution

            source_hits = [
                part[1]
                for part in (keyword_part, semantic_part)
                if part is not None
            ]
            base, metadata, fields = _combined_hit_fields(source_hits)
            components = dict(base.components)
            components.update(
                {
                    "keyword_rank": keyword_rank,
                    "keyword_score": keyword_score,
                    "keyword_contribution": float(keyword_contribution),
                    "semantic_rank": semantic_rank,
                    "semantic_score": semantic_score,
                    "semantic_contribution": float(semantic_contribution),
                    "rrf_score": float(fused_score),
                    "rrf_k": k_value,
                    "keyword_weight": kw_weight,
                    "semantic_weight": sem_weight,
                }
            )
            fused_hits.append(
                replace(
                    base,
                    chunk_id=chunk_id,
                    text=fields["text"],
                    source=fields["source"],
                    source_path=fields["source_path"],
                    heading_path=fields["heading_path"],
                    category=fields["category"],
                    chunk_index=fields["chunk_index"],
                    page=fields["page"],
                    distance=fields["distance"],
                    metadata=metadata,
                    score=float(fused_score),
                    strategy=self.strategy,
                    original_score=None,
                    original_rank=None,
                    components=components,
                )
            )

        def sort_key(hit: RetrievalHit) -> tuple[Any, ...]:
            ranks = [
                rank
                for rank in (
                    hit.components.get("keyword_rank"),
                    hit.components.get("semantic_rank"),
                )
                if isinstance(rank, int)
            ]
            best_rank = min(ranks) if ranks else 10**9
            return (-hit.score, best_rank, hit.chunk_id)

        fused_hits.sort(key=sort_key)
        result.hits = fused_hits[:limit]
        result.candidates_seen = len(order)
        result.best_score = result.hits[0].score if result.hits else None
        result.details["duplicates_removed"] = duplicates_removed
        result.details["component_candidates"] = {
            name: len(component.hits)
            for name, component in component_results.items()
        }
        result.duration_seconds = time.perf_counter() - started

        if not result.hits:
            if failures:
                result.reason = (
                    "No chunk matched the query in the remaining retriever. "
                    "Try other words, or check the metadata filter."
                )
            else:
                result.reason = (
                    "No chunk matched the query in the keyword or semantic "
                    "retriever. Try other words, or check the metadata filter."
                )
            return result

        logger.debug(
            "Hybrid retrieval finished (hits=%d, candidates=%d, partial=%s, "
            "duration_ms=%.2f)",
            len(result.hits),
            result.candidates_seen,
            result.partial,
            result.duration_seconds * 1000,
        )
        return result


__all__ = [
    "DEFAULT_KEYWORD_WEIGHT",
    "DEFAULT_RRF_K",
    "DEFAULT_SEMANTIC_WEIGHT",
    "HybridRetriever",
    "HybridRetrieverError",
    "MIN_CANDIDATE_POOL",
    "rrf_score",
    "validate_rrf_k",
    "validate_weights",
]
