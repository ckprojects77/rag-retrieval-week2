"""Week 2 retrieval strategies, reranking, query processing and orchestration.

Available strategies:

* ``bm25`` / ``keyword`` - pure-Python Okapi BM25
* ``semantic``          - cosine search in the Day 2 ChromaDB index
* ``topk``              - configurable Top-K cosine search
* ``metadata``          - validated metadata filtering, optionally combined
                          with semantic search
* ``mmr``               - Maximal Marginal Relevance for diverse results
* ``hybrid``            - BM25 plus semantic retrieval with weighted RRF

:class:`RetrievalManager` exposes all six strategies through one interface.
:class:`LocalReranker` reranks candidates locally without external calls.
"""

from __future__ import annotations

from typing import Any

from src.retrievers.base import (
    DEFAULT_SIMILARITY_METHOD,
    MAX_TOP_K,
    BaseRetriever,
    HybridRetrieverError,
    MetadataRetrieverError,
    MMRRetrieverError,
    RetrievalHit,
    RetrieverError,
    RetrieverResult,
    SemanticRetrieverError,
    build_chroma_where,
    dedupe_hits,
    hit_from_metadata,
    hit_from_record,
    metadata_matches,
    normalize_chunk_record,
    validate_min_score,
    validate_number,
    validate_query,
    validate_top_k,
)
from src.retrievers.hybrid import (
    DEFAULT_KEYWORD_WEIGHT,
    DEFAULT_RRF_K,
    DEFAULT_SEMANTIC_WEIGHT,
    HybridRetriever,
    rrf_score,
    validate_rrf_k,
    validate_weights,
)
from src.retrievers.keyword import BM25Index, BM25Retriever, tokenize
from src.retrievers.manager import (
    RETRIEVAL_STRATEGIES,
    RetrievalManager,
    normalize_strategy,
)
from src.retrievers.metadata import (
    COMBINED_STRATEGY,
    SUPPORTED_FILTER_FIELDS,
    MetadataRetriever,
)
from src.retrievers.mmr import (
    DEFAULT_MMR_LAMBDA,
    MMRRetriever,
    validate_mmr_lambda,
)
from src.retrievers.query import (
    DOMAINS,
    QUERY_TYPES,
    TECHNOLOGIES,
    QueryInfo,
    QueryProcessor,
    extract_search_terms,
    normalize_query,
    process_query,
)
from src.retrievers.rerank import LocalReranker, rerank_hits
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.topk import TOP_K_OPTIONS, TopKRetriever

_RETRIEVER_CLASSES: dict[str, type[BaseRetriever]] = {
    "keyword": BM25Retriever,
    "bm25": BM25Retriever,
    "semantic": SemanticRetriever,
    "topk": TopKRetriever,
    "metadata": MetadataRetriever,
    "mmr": MMRRetriever,
    "hybrid": HybridRetriever,
}


def create_retriever(strategy: str, **kwargs: Any) -> BaseRetriever:
    """Create one retriever by strategy name.

    Args:
        strategy: ``bm25`` (or ``keyword``), ``semantic``, ``topk``,
            ``metadata``, ``mmr`` or ``hybrid``.
        **kwargs: Arguments passed to the retriever constructor.

    Raises:
        ValueError: If the strategy is empty or unknown.
    """
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(
            "Choose a retrieval strategy: bm25, semantic, topk, metadata, "
            "mmr or hybrid."
        )
    key = strategy.strip().lower()
    retriever_class = _RETRIEVER_CLASSES.get(key)
    if retriever_class is None:
        raise ValueError(
            "Unknown retrieval strategy. Choose from: bm25 (keyword), "
            "semantic, topk, metadata, mmr, hybrid."
        )
    return retriever_class(**kwargs)


get_retriever = create_retriever
"""Alias for :func:`create_retriever`."""

__all__ = [
    "BM25Index",
    "BM25Retriever",
    "BaseRetriever",
    "COMBINED_STRATEGY",
    "DEFAULT_KEYWORD_WEIGHT",
    "DEFAULT_MMR_LAMBDA",
    "DEFAULT_RRF_K",
    "DEFAULT_SEMANTIC_WEIGHT",
    "DEFAULT_SIMILARITY_METHOD",
    "DOMAINS",
    "HybridRetriever",
    "HybridRetrieverError",
    "LocalReranker",
    "MAX_TOP_K",
    "MMRRetriever",
    "MMRRetrieverError",
    "MetadataRetriever",
    "MetadataRetrieverError",
    "QUERY_TYPES",
    "QueryInfo",
    "QueryProcessor",
    "RETRIEVAL_STRATEGIES",
    "RetrievalHit",
    "RetrievalManager",
    "RetrieverError",
    "RetrieverResult",
    "SUPPORTED_FILTER_FIELDS",
    "SemanticRetriever",
    "SemanticRetrieverError",
    "TECHNOLOGIES",
    "TOP_K_OPTIONS",
    "TopKRetriever",
    "build_chroma_where",
    "create_retriever",
    "dedupe_hits",
    "extract_search_terms",
    "get_retriever",
    "hit_from_metadata",
    "hit_from_record",
    "metadata_matches",
    "normalize_chunk_record",
    "normalize_query",
    "normalize_strategy",
    "process_query",
    "rerank_hits",
    "rrf_score",
    "tokenize",
    "validate_min_score",
    "validate_mmr_lambda",
    "validate_number",
    "validate_query",
    "validate_rrf_k",
    "validate_top_k",
    "validate_weights",
]
