"""Shared interface and helpers for the Week 2 retrieval strategies.

Every retriever returns a :class:`RetrieverResult` with a list of
:class:`RetrievalHit` objects. A hit always has the same shape:

* ``chunk_id``       - stable id of the stored chunk
* ``text``           - chunk text
* ``source``         - source file name
* ``metadata``       - the original metadata dictionary
* ``score``          - relevance score (BM25 score or cosine similarity)
* ``strategy``       - retrieval strategy that produced the hit

Validation helpers are shared here so that every strategy rejects bad input
with the same clear message. Existing Stage 2 code in :mod:`src.retrieval` is
not changed; this package is an additive Week 2 layer.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.common import PipelineError
from src.config import DEFAULT_TOP_K
from src.retrieval import validate_question
from src.vector_store import (
    InvalidFilterError,
    VectorStoreError,
    validate_filter,
)

MAX_TOP_K = 100
"""Largest result count a Week 2 retriever accepts."""

DEFAULT_SIMILARITY_METHOD = "cosine"
"""Similarity used by the local ChromaDB collection."""

_METADATA_TEXT_FIELDS = (
    "chunk_id",
    "source",
    "source_path",
    "file_type",
    "category",
    "title",
    "heading_path",
    "section_title",
    "strategy",
)
_METADATA_INT_FIELDS = ("chunk_index", "chunk_length", "page")


class RetrieverError(PipelineError):
    """Base class for retrieval failures that the user must see."""


class SemanticRetrieverError(RetrieverError, VectorStoreError):
    """Raised when the semantic vector search cannot run or fails."""


class MetadataRetrieverError(RetrieverError, VectorStoreError):
    """Raised when the metadata search cannot open or query the store."""


class MMRRetrieverError(RetrieverError, VectorStoreError):
    """Raised when MMR cannot read the stored vectors it needs."""


class HybridRetrieverError(RetrieverError):
    """Raised when a component retriever fails in hybrid retrieval."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_query(query: Any) -> str:
    """Validate and normalize a search query.

    Reuses the Stage 2 validator so empty input, non-text input, symbol-only
    input and over-long input keep the same rules.
    """
    return validate_question(query)


def validate_top_k(top_k: Any, *, max_top_k: int = MAX_TOP_K) -> int:
    """Return a valid result count or raise ``ValueError``."""
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= max_top_k
    ):
        raise ValueError(
            f"top_k must be a whole number from 1 to {max_top_k}."
        )
    return top_k


def validate_candidate_k(candidate_k: Any) -> int:
    """Return a valid candidate pool size or raise ``ValueError``."""
    if (
        isinstance(candidate_k, bool)
        or not isinstance(candidate_k, int)
        or not 1 <= candidate_k <= MAX_TOP_K
    ):
        raise ValueError(
            f"candidate_k must be a whole number from 1 to {MAX_TOP_K}."
        )
    return candidate_k


def validate_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Return a finite number inside the optional range, or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be {minimum} or greater.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be {maximum} or lower.")
    return number


def validate_min_score(min_score: Any) -> float | None:
    """Validate a cosine similarity threshold in ``[-1.0, 1.0]``."""
    if min_score is None:
        return None
    value = validate_number(min_score, "min_score", minimum=-1.0, maximum=1.0)
    return value


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalHit:
    """One chunk returned by a retrieval strategy."""

    chunk_id: str
    text: str
    source: str
    score: float
    strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str = ""
    heading_path: str = ""
    category: str = ""
    chunk_index: int | None = None
    page: int | None = None
    distance: float | None = None
    original_score: float | None = None
    original_rank: int | None = None
    components: dict[str, Any] = field(default_factory=dict)

    @property
    def relevance_score(self) -> float:
        """Alias for ``score``, used by comparison tools and reports."""
        return self.score

    @property
    def citation(self) -> str:
        """Short human-readable source, such as ``docker.md - Docker > Images``."""
        if self.heading_path:
            return f"{self.source} ({self.heading_path})"
        return self.source

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary with all standard hit fields."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "source_path": self.source_path,
            "heading_path": self.heading_path,
            "category": self.category,
            "metadata": dict(self.metadata),
            "score": round(float(self.score), 4),
            "relevance_score": round(float(self.score), 4),
            "strategy": self.strategy,
            "chunk_index": self.chunk_index,
            "page": self.page,
            "distance": (
                round(float(self.distance), 4)
                if self.distance is not None
                else None
            ),
            "original_score": (
                round(float(self.original_score), 4)
                if self.original_score is not None
                else None
            ),
            "original_rank": self.original_rank,
            "components": dict(self.components),
        }


@dataclass
class RetrieverResult:
    """Outcome of one retrieval call."""

    query: str = ""
    hits: list[RetrievalHit] = field(default_factory=list)
    strategy: str = "base"
    top_k: int = DEFAULT_TOP_K
    filters: dict[str, Any] | None = None
    min_score: float | None = None
    reason: str | None = None
    candidates_seen: int = 0
    best_score: float | None = None
    duration_seconds: float = 0.0
    partial: bool = False
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def results(self) -> list[RetrievalHit]:
        """Alias for ``hits``."""
        return self.hits

    @property
    def chunks(self) -> list[RetrievalHit]:
        """Compatibility alias for code that uses the Stage 2 name."""
        return self.hits

    @property
    def has_results(self) -> bool:
        return bool(self.hits)

    @property
    def has_context(self) -> bool:
        """Compatibility alias for :attr:`has_results`."""
        return bool(self.hits)

    @property
    def citations(self) -> list[str]:
        return [hit.citation for hit in self.hits]

    @property
    def scores(self) -> list[float]:
        return [hit.score for hit in self.hits]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "strategy": self.strategy,
            "top_k": self.top_k,
            "filters": dict(self.filters) if self.filters else None,
            "min_score": self.min_score,
            "reason": self.reason,
            "candidates_seen": self.candidates_seen,
            "best_score": (
                round(float(self.best_score), 4)
                if self.best_score is not None
                else None
            ),
            "duration_seconds": round(float(self.duration_seconds), 6),
            "partial": bool(self.partial),
            "warnings": list(self.warnings),
            "details": dict(self.details),
            "hits": [hit.as_dict() for hit in self.hits],
        }


# ---------------------------------------------------------------------------
# Chunk and metadata helpers
# ---------------------------------------------------------------------------


def _field(record: Mapping[str, Any], key: str) -> Any:
    value = record.get(key)
    if value in (None, ""):
        nested = record.get("metadata")
        if isinstance(nested, Mapping):
            value = nested.get(key)
    return value


def _text_or_empty(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def normalize_chunk_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one JSONL or Chroma-style chunk record.

    Raises:
        ValueError: If the record is not a mapping or has no usable
            ``chunk_id``, ``text`` or ``source``.
    """
    if not isinstance(record, Mapping):
        raise ValueError("A chunk record must be a mapping.")

    chunk_id = _field(record, "chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("Chunk record is missing a non-empty chunk_id.")
    text = _field(record, "text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Chunk {chunk_id!r} has no usable text.")
    source = _field(record, "source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Chunk {chunk_id!r} is missing a source.")

    nested = record.get("metadata")
    metadata: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
    for key in _METADATA_TEXT_FIELDS + _METADATA_INT_FIELDS:
        if key not in metadata and key in record and record[key] is not None:
            metadata[key] = record[key]
    metadata.setdefault("chunk_id", chunk_id.strip())
    metadata.setdefault("source", source.strip())

    normalized: dict[str, Any] = {
        "chunk_id": chunk_id.strip(),
        "text": text,
        "source": source.strip(),
        "source_path": _text_or_empty(_field(record, "source_path")),
        "heading_path": _text_or_empty(_field(record, "heading_path")),
        "category": _text_or_empty(_field(record, "category")),
        "chunk_index": _int_or_none(_field(record, "chunk_index")),
        "strategy": _text_or_empty(_field(record, "strategy")) or None,
        "page": _int_or_none(_field(record, "page")),
        "metadata": metadata,
    }
    return normalized


def hit_from_metadata(
    metadata: Mapping[str, Any] | None,
    text: str,
    chunk_id: str,
    score: float,
    strategy: str,
    *,
    distance: float | None = None,
) -> RetrievalHit:
    """Build a :class:`RetrievalHit` from stored ChromaDB metadata."""
    meta = dict(metadata) if isinstance(metadata, Mapping) else {}
    return RetrievalHit(
        chunk_id=str(meta.get("chunk_id") or chunk_id or ""),
        text=str(text or ""),
        source=_text_or_empty(meta.get("source")),
        score=float(score),
        strategy=strategy,
        metadata=meta,
        source_path=_text_or_empty(meta.get("source_path")),
        heading_path=_text_or_empty(meta.get("heading_path")),
        category=_text_or_empty(meta.get("category")),
        chunk_index=_int_or_none(meta.get("chunk_index")),
        page=_int_or_none(meta.get("page")),
        distance=distance,
    )


def hit_from_record(
    record: Mapping[str, Any],
    score: float,
    strategy: str,
    *,
    distance: float | None = None,
) -> RetrievalHit:
    """Build a :class:`RetrievalHit` from a normalized chunk record."""
    return hit_from_metadata(
        record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {},
        str(record.get("text") or ""),
        str(record.get("chunk_id") or ""),
        score,
        strategy,
        distance=distance,
    )


def dedupe_hits(
    hits: Iterable[RetrievalHit],
    limit: int | None = None,
) -> list[RetrievalHit]:
    """Remove duplicate chunk IDs, keeping the highest score and first order.

    The input hits are expected to be ranked already. When the same chunk ID
    appears again with a higher score, that better hit replaces the first one.
    """
    best: dict[str, RetrievalHit] = {}
    order: list[str] = []
    for position, hit in enumerate(hits):
        key = hit.chunk_id or f"__missing_id_{position}"
        if key not in best:
            order.append(key)
            best[key] = hit
        elif hit.score > best[key].score:
            best[key] = hit
    result = [best[key] for key in order]
    return result if limit is None else result[:limit]


def build_chroma_where(
    filters: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate a user filter and build a safe ChromaDB ``where`` clause.

    Only the allowlisted fields and ``$eq`` / ``$in`` operators from
    :func:`src.vector_store.validate_filter` are accepted. Multiple fields
    are joined with ``$and`` internally. No user-supplied query expression is
    passed to the database.
    """
    clean = validate_filter(filters)
    if not clean:
        return None
    if len(clean) == 1:
        return clean
    return {"$and": [{key: value} for key, value in clean.items()]}


def metadata_matches(
    metadata: Mapping[str, Any],
    clean_filters: Mapping[str, Any],
) -> bool:
    """Return ``True`` when stored metadata satisfies validated filters.

    ``clean_filters`` must already come from :func:`validate_filter`. Missing
    metadata fields never match a filter.
    """
    for field_name, condition in clean_filters.items():
        value = metadata.get(field_name)
        if value is None or isinstance(value, Mapping):
            return False
        if isinstance(condition, Mapping):
            if "$eq" in condition:
                if value != condition["$eq"]:
                    return False
            elif "$in" in condition:
                if value not in condition["$in"]:
                    return False
            else:  # pragma: no cover - validate_filter blocks other operators
                return False
        elif value != condition:
            return False
    return True


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaseRetriever(ABC):
    """Common interface for all retrieval strategies."""

    strategy: str = "base"

    @abstractmethod
    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> RetrieverResult:
        """Return ranked chunks for a query and optional metadata filters."""

    def search(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        **kwargs: Any,
    ) -> RetrieverResult:
        """Alias for :meth:`retrieve`."""
        return self.retrieve(query, top_k=top_k, **kwargs)


__all__ = [
    "BaseRetriever",
    "DEFAULT_SIMILARITY_METHOD",
    "MAX_TOP_K",
    "HybridRetrieverError",
    "MetadataRetrieverError",
    "MMRRetrieverError",
    "RetrievalHit",
    "RetrieverError",
    "RetrieverResult",
    "SemanticRetrieverError",
    "build_chroma_where",
    "dedupe_hits",
    "hit_from_metadata",
    "hit_from_record",
    "metadata_matches",
    "normalize_chunk_record",
    "validate_candidate_k",
    "validate_min_score",
    "validate_number",
    "validate_query",
    "validate_top_k",
]
