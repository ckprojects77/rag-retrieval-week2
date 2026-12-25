"""Metadata retrieval with validated, allowlisted filters.

The current chunk schema stores these string metadata fields: ``category``,
``source``, ``source_path``, ``file_type``, ``title``, ``heading_path``,
``strategy`` and ``chunk_id``. Only these allowlisted fields can be used in a
filter. The query language is limited to equality and ``$in``; no arbitrary
database expression from user input reaches ChromaDB.

A recognised technology (for example Docker or Kubernetes) is represented by
the ``source`` or ``title`` field in the current schema. There is no separate
``technology`` field, so that name is not accepted as a filter.

Metadata retrieval can run alone or combine its filter with semantic search.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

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
    MetadataRetrieverError,
    RetrievalHit,
    RetrieverResult,
    build_chroma_where,
    hit_from_metadata,
    metadata_matches,
    validate_query,
    validate_top_k,
)
from src.retrievers.semantic import SemanticRetriever
from src.vector_store import (
    ALLOWED_FILTER_FIELDS,
    InvalidFilterError,
    VectorStoreError,
    get_collection,
    validate_collection_name,
    validate_filter,
)

logger = logging.getLogger(__name__)

COMBINED_STRATEGY = "metadata+semantic"
"""Strategy label for metadata filtering combined with semantic search."""

SUPPORTED_FILTER_FIELDS: tuple[str, ...] = tuple(sorted(ALLOWED_FILTER_FIELDS))
"""Metadata fields that filtering actually supports."""

MAX_METADATA_PAGE_SIZE = 500


class MetadataRetriever(BaseRetriever):
    """Retrieve chunks by validated metadata filters.

    Args:
        embeddings: Optional embeddings object used when semantic search is
            combined with a metadata filter.
        index_dir: ChromaDB folder. Defaults to ``index/``.
        collection_name: ChromaDB collection name.
        semantic_retriever: Optional ready-made semantic retriever to reuse.
        vectorstore_dir: Folder that holds ``index_metadata.json``.
        check_index_metadata: Passed to the semantic retriever when one is
            created for combined retrieval.
        max_top_k: Largest accepted result count.

    Example:
        >>> retriever = MetadataRetriever()
        >>> result = retriever.by_category("cloud", top_k=5)
        >>> combined = retriever.retrieve(
        ...     "Amazon EC2", filters={"category": "cloud"}, semantic=True
        ... )
    """

    strategy = "metadata"

    def __init__(
        self,
        embeddings=None,
        *,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        semantic_retriever: SemanticRetriever | None = None,
        vectorstore_dir: Path | str = VECTORSTORE_DIR,
        check_index_metadata: bool = True,
        max_top_k: int = MAX_TOP_K,
    ) -> None:
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self.collection_name = validate_collection_name(collection_name)
        self.semantic_retriever = semantic_retriever
        self.vectorstore_dir = Path(vectorstore_dir)
        self.check_index_metadata = bool(check_index_metadata)
        self.max_top_k = max_top_k
        self._collection_obj = None

    # -- resources ---------------------------------------------------------

    def _collection(self):
        if self._collection_obj is None:
            try:
                self._collection_obj = get_collection(
                    self.index_dir,
                    self.collection_name,
                    create=False,
                )
            except VectorStoreError as exc:
                raise MetadataRetrieverError(str(exc)) from exc
            except InvalidFilterError as exc:
                raise MetadataRetrieverError(str(exc)) from exc
            except Exception as exc:
                logger.warning(
                    "Could not open the vector index (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                raise MetadataRetrieverError(
                    "The vector index could not be opened. Rebuild it with "
                    "`python indexing.py --rebuild`, then try again."
                ) from exc
        return self._collection_obj

    def _semantic(self) -> SemanticRetriever:
        if self.semantic_retriever is None:
            self.semantic_retriever = SemanticRetriever(
                self.embeddings,
                index_dir=self.index_dir,
                collection_name=self.collection_name,
                vectorstore_dir=self.vectorstore_dir,
                check_index_metadata=self.check_index_metadata,
                max_top_k=self.max_top_k,
            )
        return self.semantic_retriever

    # -- public API --------------------------------------------------------

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        semantic: bool = False,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Retrieve chunks by metadata, or by metadata plus semantic search.

        Args:
            query: Question text. It is only required when ``semantic`` is
                ``True``. For a pure metadata lookup the query is optional.
            top_k: Number of chunks to return.
            filters: Validated metadata filters, for example
                ``{"category": "cloud", "file_type": "markdown"}``.
            semantic: When ``True``, rank the filtered chunks by similarity
                to ``query`` using :class:`SemanticRetriever`.
            min_score: Optional cosine threshold for semantic mode.

        Raises:
            ValueError: For an invalid result count, missing filter, missing
                query in semantic mode, or invalid query text.
            InvalidFilterError: For a disallowed field, operator or value.
            MetadataRetrieverError: If the index cannot be opened or read.
        """
        started = time.perf_counter()
        limit = validate_top_k(top_k, max_top_k=self.max_top_k)
        clean_filters = validate_filter(filters)

        if semantic:
            if clean_filters is None:
                raise ValueError(
                    "Semantic metadata retrieval needs at least one filter, "
                    "for example {'category': 'cloud'}."
                )
            cleaned_query = validate_query(query)
            semantic_result = self._semantic().retrieve(
                cleaned_query,
                top_k=limit,
                filters=clean_filters,
                min_score=min_score,
            )
            combined_hits = [
                replace(hit, strategy=COMBINED_STRATEGY)
                for hit in semantic_result.hits
            ]
            combined = replace(
                semantic_result,
                hits=combined_hits,
                strategy=COMBINED_STRATEGY,
            )
            combined.duration_seconds = time.perf_counter() - started
            return combined

        if query is not None and not isinstance(query, str):
            raise ValueError("query must be text or None.")
        query_text = " ".join((query or "").split())
        if clean_filters is None:
            raise ValueError(
                "Give at least one metadata filter, for example "
                "{'category': 'cloud'} or {'source': 'docker.md'}."
            )

        result = RetrieverResult(
            query=query_text,
            strategy=self.strategy,
            top_k=limit,
            filters=clean_filters,
        )

        collection = self._collection()
        try:
            total = int(collection.count())
        except Exception as exc:
            logger.warning(
                "Could not count the vector index (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc))[:300],
            )
            raise MetadataRetrieverError(
                "Could not read the vector index. Rebuild it with "
                "`python indexing.py --rebuild`, then try again."
            ) from exc

        if total == 0:
            result.reason = (
                "The vector index is empty. Run `python indexing.py` to build it."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        where = build_chroma_where(clean_filters)
        page_size = min(max(limit * 2, 50), MAX_METADATA_PAGE_SIZE)
        offset = 0
        examined = 0
        seen: set[str] = set()
        hits: list[RetrievalHit] = []

        while len(hits) < limit:
            try:
                page = collection.get(
                    where=where,
                    include=["documents", "metadatas"],
                    limit=page_size,
                    offset=offset,
                )
            except Exception as exc:
                logger.warning(
                    "Metadata query failed (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                raise MetadataRetrieverError(
                    "The metadata query failed. The index may be damaged. "
                    "Rebuild it with `python indexing.py --rebuild`, then try "
                    "again."
                ) from exc

            ids = page.get("ids") or []
            if not ids:
                break
            documents = page.get("documents") or []
            metadatas = page.get("metadatas") or []
            examined += len(ids)

            for position, row_id in enumerate(ids):
                text = documents[position] if position < len(documents) else ""
                metadata = (
                    metadatas[position] if position < len(metadatas) else {}
                )
                if not isinstance(metadata, Mapping):
                    metadata = {}
                if not metadata_matches(metadata, clean_filters):
                    continue
                chunk_id = str(metadata.get("chunk_id") or row_id or "")
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                hits.append(
                    hit_from_metadata(
                        metadata,
                        str(text or ""),
                        chunk_id,
                        1.0,
                        self.strategy,
                    )
                )
                if len(hits) >= limit:
                    break

            if len(ids) < page_size:
                break
            offset += len(ids)

        result.candidates_seen = examined
        result.duration_seconds = time.perf_counter() - started
        if not hits:
            result.reason = (
                "No chunks matched the metadata filter. Check the filter "
                "values, or index the documents again."
            )
            return result

        result.hits = hits
        result.best_score = 1.0
        logger.debug(
            "Metadata retrieval finished (hits=%d, examined=%d, duration_ms=%.2f)",
            len(hits),
            examined,
            result.duration_seconds * 1000,
        )
        return result

    # -- convenience methods ----------------------------------------------

    def by_category(self, category: str, top_k: int = DEFAULT_TOP_K) -> RetrieverResult:
        """Retrieve chunks in one category, for example ``cloud``."""
        return self.retrieve(top_k=top_k, filters={"category": category})

    def by_source(self, source: str, top_k: int = DEFAULT_TOP_K) -> RetrieverResult:
        """Retrieve chunks from one source file, for example ``docker.md``."""
        return self.retrieve(top_k=top_k, filters={"source": source})

    def by_file_type(self, file_type: str, top_k: int = DEFAULT_TOP_K) -> RetrieverResult:
        """Retrieve chunks with one file type, for example ``markdown``."""
        return self.retrieve(top_k=top_k, filters={"file_type": file_type})

    def by_title(self, title: str, top_k: int = DEFAULT_TOP_K) -> RetrieverResult:
        """Retrieve chunks with one document title."""
        return self.retrieve(top_k=top_k, filters={"title": title})

    def retrieve_semantic(
        self,
        query: str,
        filters: Mapping[str, Any],
        top_k: int = DEFAULT_TOP_K,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Combine metadata filtering with semantic similarity ranking."""
        return self.retrieve(
            query,
            top_k=top_k,
            filters=filters,
            semantic=True,
            min_score=min_score,
        )


__all__ = [
    "COMBINED_STRATEGY",
    "MetadataRetriever",
    "MetadataRetrieverError",
    "SUPPORTED_FILTER_FIELDS",
]
