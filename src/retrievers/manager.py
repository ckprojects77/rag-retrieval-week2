"""Retrieval orchestrator for the six Week 2 strategies.

The manager exposes one common interface for BM25, semantic, Top-K, metadata,
MMR and hybrid retrieval. It validates input before any index access, reuses
one retriever instance per strategy, and attaches safe query analysis to
``RetrieverResult.details``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.retrievers.base import (
    MAX_TOP_K,
    BaseRetriever,
    RetrieverError,
    RetrieverResult,
    validate_min_score,
    validate_top_k,
)
from src.retrievers.hybrid import HybridRetriever
from src.retrievers.keyword import BM25Retriever
from src.retrievers.metadata import MetadataRetriever
from src.retrievers.mmr import MMRRetriever
from src.retrievers.query import QueryInfo, process_query
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.topk import TopKRetriever
from src.vector_store import (
    validate_collection_name,
    validate_filter,
)

RETRIEVAL_STRATEGIES: tuple[str, ...] = (
    "bm25",
    "semantic",
    "topk",
    "metadata",
    "mmr",
    "hybrid",
)
"""Canonical strategy names in the Week 2 retrieval manager."""

STRATEGY_ALIASES: dict[str, str] = {
    "keyword": "bm25",
    "bm25": "bm25",
    "semantic": "semantic",
    "topk": "topk",
    "metadata": "metadata",
    "mmr": "mmr",
    "hybrid": "hybrid",
}

_CONSTRUCTION_OPTIONS: dict[str, frozenset[str]] = {
    "bm25": frozenset({"k1", "b", "min_score"}),
    "semantic": frozenset({"min_score"}),
    "topk": frozenset({"min_score"}),
    "metadata": frozenset(),
    "mmr": frozenset({"lambda_param", "candidate_k", "min_score"}),
    "hybrid": frozenset(
        {
            "keyword_weight",
            "semantic_weight",
            "rrf_k",
            "candidate_k",
            "min_score",
            "allow_partial",
        }
    ),
}

_CALL_OPTIONS: dict[str, frozenset[str]] = {
    "bm25": frozenset({"min_score"}),
    "semantic": frozenset({"min_score"}),
    "topk": frozenset({"min_score"}),
    "metadata": frozenset({"semantic", "min_score"}),
    "mmr": frozenset({"lambda_param", "candidate_k", "min_score"}),
    "hybrid": frozenset(
        {
            "keyword_weight",
            "semantic_weight",
            "rrf_k",
            "candidate_k",
            "min_score",
            "allow_partial",
        }
    ),
}


def _validate_limit(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= MAX_TOP_K
    ):
        raise ValueError(
            f"{name} must be a whole number from 1 to {MAX_TOP_K}."
        )
    return value


def normalize_strategy(strategy: Any) -> str:
    """Return a canonical strategy name or raise ``ValueError``."""
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(
            "Choose a retrieval strategy: bm25, semantic, topk, metadata, "
            "mmr or hybrid."
        )
    canonical = STRATEGY_ALIASES.get(strategy.strip().lower())
    if canonical is None:
        raise ValueError(
            "Unknown retrieval strategy. Choose from: "
            f"{', '.join(RETRIEVAL_STRATEGIES)}."
        )
    return canonical


class RetrievalManager:
    """One validated interface for all six retrieval strategies.

    Args:
        embeddings: Embeddings object shared by semantic strategies.
        chunks: Chunk records for BM25 and hybrid retrieval.
        chunks_path: JSONL chunks file when ``chunks`` is ``None``.
        index_dir: ChromaDB folder.
        collection_name: ChromaDB collection name.
        vectorstore_dir: Folder that holds ``index_metadata.json``.
        check_index_metadata: Passed to semantic retrievers.
        retrievers: Optional mapping of strategy name to an existing
            retriever. Injected retrievers take priority over construction.
        strategy_options: Optional constructor options per strategy, for
            example ``{"mmr": {"lambda_param": 0.5}}``.
        default_top_k: Result count used when ``top_k`` is ``None``.
        max_top_k: Largest accepted result count.

    Raises:
        ValueError: For invalid settings, options or injected retrievers.
    """

    def __init__(
        self,
        *,
        embeddings=None,
        chunks=None,
        chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        vectorstore_dir: Path | str = VECTORSTORE_DIR,
        check_index_metadata: bool = True,
        retrievers: Mapping[str, Any] | None = None,
        strategy_options: Mapping[str, Mapping[str, Any]] | None = None,
        default_top_k: int = DEFAULT_TOP_K,
        max_top_k: int = MAX_TOP_K,
    ) -> None:
        self.embeddings = embeddings
        self.chunks = chunks
        self.chunks_path = Path(chunks_path)
        self.index_dir = Path(index_dir)
        self.collection_name = validate_collection_name(collection_name)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.check_index_metadata = bool(check_index_metadata)
        self.max_top_k = _validate_limit(max_top_k, "max_top_k")
        self.default_top_k = _validate_limit(default_top_k, "default_top_k")
        if self.default_top_k > self.max_top_k:
            raise ValueError(
                "default_top_k must not be greater than max_top_k."
            )

        self._retrievers: dict[str, Any] = {}
        self._strategy_options: dict[str, dict[str, Any]] = {}

        if retrievers is not None:
            if not isinstance(retrievers, Mapping):
                raise ValueError(
                    "retrievers must be a mapping of strategy name to "
                    "retriever."
                )
            for name, retriever in retrievers.items():
                canonical = normalize_strategy(name)
                if canonical in self._retrievers:
                    raise ValueError(
                        "A retriever was given more than once for strategy "
                        f"{canonical!r}."
                    )
                if not callable(getattr(retriever, "retrieve", None)):
                    raise ValueError(
                        f"The retriever for {canonical!r} must provide a "
                        "retrieve method."
                    )
                self._retrievers[canonical] = retriever

        if strategy_options is not None:
            if not isinstance(strategy_options, Mapping):
                raise ValueError(
                    "strategy_options must be a mapping of strategy name to "
                    "an option mapping."
                )
            for name, options in strategy_options.items():
                canonical = normalize_strategy(name)
                if canonical in self._strategy_options:
                    raise ValueError(
                        "Strategy options were given more than once for "
                        f"strategy {canonical!r}."
                    )
                if not isinstance(options, Mapping):
                    raise ValueError(
                        f"Options for strategy {canonical!r} must be a "
                        "mapping."
                    )
                allowed = _CONSTRUCTION_OPTIONS[canonical]
                unknown = sorted(
                    str(key) for key in options if key not in allowed
                )
                if unknown:
                    raise ValueError(
                        f"Unknown option(s) for strategy {canonical!r}: "
                        f"{', '.join(unknown)}. Allowed: "
                        f"{', '.join(sorted(allowed)) or '(none)'}."
                    )
                self._strategy_options[canonical] = dict(options)

    # -- retriever creation ------------------------------------------------

    @property
    def strategies(self) -> tuple[str, ...]:
        """Canonical strategy names exposed by this manager."""
        return RETRIEVAL_STRATEGIES

    def get_retriever(self, strategy: str) -> BaseRetriever:
        """Return the cached retriever for ``strategy``, creating it once."""
        canonical = normalize_strategy(strategy)
        cached = self._retrievers.get(canonical)
        if cached is not None:
            return cached

        options = dict(self._strategy_options.get(canonical, {}))
        common: dict[str, Any] = {
            "embeddings": self.embeddings,
            "index_dir": self.index_dir,
            "collection_name": self.collection_name,
            "vectorstore_dir": self.vectorstore_dir,
            "check_index_metadata": self.check_index_metadata,
            "max_top_k": self.max_top_k,
        }
        if canonical == "bm25":
            kwargs: dict[str, Any] = {
                "chunks": self.chunks,
                "chunks_path": self.chunks_path,
                "max_top_k": self.max_top_k,
            }
            kwargs.update(options)
            retriever: Any = BM25Retriever(**kwargs)
        elif canonical == "semantic":
            kwargs = dict(common)
            kwargs.update(options)
            retriever = SemanticRetriever(**kwargs)
        elif canonical == "topk":
            kwargs = dict(common)
            kwargs.update(options)
            retriever = TopKRetriever(**kwargs)
        elif canonical == "metadata":
            kwargs = dict(common)
            kwargs.update(options)
            retriever = MetadataRetriever(**kwargs)
        elif canonical == "mmr":
            kwargs = dict(common)
            kwargs.update(options)
            retriever = MMRRetriever(**kwargs)
        else:
            kwargs = dict(common)
            kwargs["chunks"] = self.chunks
            kwargs["chunks_path"] = self.chunks_path
            kwargs.update(options)
            retriever = HybridRetriever(**kwargs)

        self._retrievers[canonical] = retriever
        return retriever

    # -- shared validation -------------------------------------------------

    def _prepare(
        self,
        query: Any,
        top_k: int | None,
        filters: Mapping[str, Any] | None,
        *,
        query_required: bool = True,
    ) -> tuple[Any, int, dict[str, Any] | None, QueryInfo | None]:
        limit = (
            self.default_top_k
            if top_k is None
            else validate_top_k(top_k, max_top_k=self.max_top_k)
        )
        clean_filters = validate_filter(filters)
        if query_required:
            info = process_query(query)
            return info.normalized, limit, clean_filters, info
        if query is None:
            return None, limit, clean_filters, None
        if not isinstance(query, str):
            raise ValueError("query must be text or None.")
        if not query.strip():
            return "", limit, clean_filters, None
        info = process_query(query)
        return info.normalized, limit, clean_filters, info

    def _finalize(
        self,
        result: Any,
        canonical: str,
        info: QueryInfo | None,
    ) -> RetrieverResult:
        if not isinstance(result, RetrieverResult):
            raise RetrieverError(
                f"The {canonical} retriever returned an unexpected result."
            )
        if info is not None:
            details = dict(result.details)
            details["query_type"] = info.query_type
            details["technologies"] = list(info.technologies)
            details["domains"] = list(info.domains)
            result.details = details
        return result

    # -- public strategy methods ------------------------------------------

    def retrieve(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        strategy: str = "bm25",
        **options: Any,
    ) -> RetrieverResult:
        """Run one strategy with the shared interface."""
        canonical = normalize_strategy(strategy)
        allowed = _CALL_OPTIONS[canonical]
        unknown = sorted(key for key in options if key not in allowed)
        if unknown:
            raise ValueError(
                f"Unknown option(s) for strategy {canonical!r}: "
                f"{', '.join(unknown)}. Allowed: "
                f"{', '.join(sorted(allowed)) or '(none)'}."
            )
        handler = getattr(self, canonical)
        return handler(query, top_k=top_k, filters=filters, **options)

    def search(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        strategy: str = "bm25",
        **options: Any,
    ) -> RetrieverResult:
        """Alias for :meth:`retrieve`."""
        return self.retrieve(
            query,
            top_k=top_k,
            filters=filters,
            strategy=strategy,
            **options,
        )

    def bm25(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """BM25 keyword retrieval."""
        query_text, limit, clean, info = self._prepare(
            query, top_k, filters
        )
        retriever = self.get_retriever("bm25")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            min_score=min_score,
        )
        return self._finalize(result, "bm25", info)

    def semantic(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Semantic cosine retrieval."""
        query_text, limit, clean, info = self._prepare(
            query, top_k, filters
        )
        retriever = self.get_retriever("semantic")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            min_score=min_score,
        )
        return self._finalize(result, "semantic", info)

    def topk(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Configurable Top-K retrieval."""
        query_text, limit, clean, info = self._prepare(
            query, top_k, filters
        )
        retriever = self.get_retriever("topk")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            min_score=min_score,
        )
        return self._finalize(result, "topk", info)

    def metadata(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        semantic: bool = False,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Metadata retrieval, optionally combined with semantic ranking."""
        if not isinstance(semantic, bool):
            raise ValueError("semantic must be True or False.")
        if min_score is not None:
            validate_min_score(min_score)
        query_text, limit, clean, info = self._prepare(
            query,
            top_k,
            filters,
            query_required=semantic,
        )
        if clean is None:
            raise ValueError(
                "Give at least one metadata filter, for example "
                "{'category': 'cloud'} or {'source': 'docker.md'}."
            )
        retriever = self.get_retriever("metadata")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            semantic=semantic,
            min_score=min_score,
        )
        return self._finalize(result, "metadata", info)

    def mmr(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        lambda_param: float | None = None,
        candidate_k: int | None = None,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """MMR retrieval for relevant and diverse chunks."""
        query_text, limit, clean, info = self._prepare(
            query, top_k, filters
        )
        retriever = self.get_retriever("mmr")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            lambda_param=lambda_param,
            candidate_k=candidate_k,
            min_score=min_score,
        )
        return self._finalize(result, "mmr", info)

    def hybrid(
        self,
        query: Any = None,
        top_k: int | None = None,
        filters: Mapping[str, Any] | None = None,
        *,
        keyword_weight: float | None = None,
        semantic_weight: float | None = None,
        rrf_k: float | None = None,
        candidate_k: int | None = None,
        allow_partial: bool | None = None,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Hybrid BM25 and semantic retrieval with weighted RRF."""
        query_text, limit, clean, info = self._prepare(
            query, top_k, filters
        )
        retriever = self.get_retriever("hybrid")
        result = retriever.retrieve(
            query_text,
            top_k=limit,
            filters=clean,
            keyword_weight=keyword_weight,
            semantic_weight=semantic_weight,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
            allow_partial=allow_partial,
            min_score=min_score,
        )
        return self._finalize(result, "hybrid", info)


__all__ = [
    "RETRIEVAL_STRATEGIES",
    "RetrievalManager",
    "STRATEGY_ALIASES",
    "normalize_strategy",
]
