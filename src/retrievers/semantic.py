"""Semantic retrieval from the local ChromaDB index.

This strategy reuses the Day 2 layers:

* :mod:`src.embeddings` embeds the query with the same model that built the
  index and caches repeated queries;
* :mod:`src.vector_store` returns one cached ChromaDB collection per folder;
* existing chunk metadata and cosine scores are preserved.

The index stores normalised vectors and uses cosine distance, so similarity
is ``1 - distance``. A vector-size check compares the query vector with a
stored vector before the search; a mismatch stops with a clear message.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping

from src.common import (
    MissingAPIKeyError,
    QuotaExhaustedError,
    RateLimitError,
)
from src.config import (
    BASE_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.embeddings import (
    DEFAULT_CACHE_SIZE,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingService,
    create_embeddings,
)
from src.logging_utils import redact_secrets
from src.retrievers.base import (
    DEFAULT_SIMILARITY_METHOD,
    MAX_TOP_K,
    BaseRetriever,
    RetrievalHit,
    RetrieverResult,
    SemanticRetrieverError,
    build_chroma_where,
    dedupe_hits,
    hit_from_metadata,
    validate_min_score,
    validate_query,
    validate_top_k,
)
from src.vector_store import (
    InvalidCollectionNameError,
    VectorStoreError,
    check_metadata_matches,
    get_collection,
    read_index_metadata,
    validate_collection_name,
    validate_filter,
)

logger = logging.getLogger(__name__)


def _same_index_dir(recorded: Any, current: Path) -> bool:
    """Return ``True`` when a metadata ``index_dir`` names this folder."""
    if not isinstance(recorded, (str, Path)) or not str(recorded).strip():
        return False
    candidate = Path(recorded).expanduser()
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    try:
        return candidate.resolve(strict=False) == current.resolve(strict=False)
    except OSError:  # pragma: no cover - unusual filesystem error
        return False


class SemanticRetriever(BaseRetriever):
    """Search the persistent ChromaDB collection with cosine similarity.

    Args:
        embeddings: An :class:`~src.embeddings.EmbeddingService`, a raw
            LangChain-style embeddings object, or ``None`` to create the
            shared Gemini embedding service lazily.
        index_dir: ChromaDB folder. Defaults to ``index/``.
        collection_name: ChromaDB collection name.
        min_score: Minimum cosine similarity. ``None`` disables the threshold.
        vectorstore_dir: Folder that holds ``index_metadata.json``.
        check_index_metadata: Validate the metadata file when it describes
            this index folder and collection.
        max_top_k: Largest accepted result count.

    Raises:
        ValueError: For an invalid collection name or score threshold.
    """

    strategy = "semantic"
    similarity_method = DEFAULT_SIMILARITY_METHOD

    def __init__(
        self,
        embeddings=None,
        *,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        min_score: float | None = DEFAULT_MIN_SCORE,
        vectorstore_dir: Path | str = VECTORSTORE_DIR,
        check_index_metadata: bool = True,
        max_top_k: int = MAX_TOP_K,
    ) -> None:
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self.collection_name = validate_collection_name(collection_name)
        self.min_score = validate_min_score(min_score)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.check_index_metadata = bool(check_index_metadata)
        self.max_top_k = max_top_k
        self._service: EmbeddingService | None = None
        self._collection_obj = None
        self._stored_dimension: int | None = None
        self._stored_dimension_checked = False
        self._metadata_checked = False

    # -- lazy resources ----------------------------------------------------

    def _embedding_service(self) -> EmbeddingService:
        if self._service is None:
            if self.embeddings is None:
                self._service = create_embeddings()
            elif isinstance(self.embeddings, EmbeddingService):
                self._service = self.embeddings
            else:
                if not callable(getattr(self.embeddings, "embed_query", None)) or not callable(
                    getattr(self.embeddings, "embed_documents", None)
                ):
                    raise TypeError(
                        "embeddings must provide embed_documents and embed_query."
                    )
                self._service = EmbeddingService(
                    self.embeddings,
                    expected_dimension=None,
                    cache_size=DEFAULT_CACHE_SIZE,
                )
        return self._service

    @property
    def embedding_model(self) -> str:
        """Model name of the active embedding service."""
        return self._embedding_service().model

    def _collection(self):
        if self._collection_obj is None:
            try:
                self._collection_obj = get_collection(
                    self.index_dir,
                    self.collection_name,
                    create=False,
                )
            except VectorStoreError as exc:
                raise SemanticRetrieverError(str(exc)) from exc
            except InvalidCollectionNameError as exc:
                raise SemanticRetrieverError(str(exc)) from exc
            except Exception as exc:
                logger.warning(
                    "Could not open the vector index (%s): %s",
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                raise SemanticRetrieverError(
                    "The vector index could not be opened. Rebuild it with "
                    "`python indexing.py --rebuild`, then try again."
                ) from exc
        return self._collection_obj

    def _read_stored_dimension(self, collection) -> int | None:
        if self._stored_dimension_checked:
            return self._stored_dimension
        try:
            page = collection.get(limit=1, include=["embeddings"])
            embeddings = page.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                first = embeddings[0]
                if first is not None:
                    self._stored_dimension = len(first)
        except Exception as exc:
            logger.warning(
                "Could not read a stored vector dimension (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc))[:300],
            )
            raise SemanticRetrieverError(
                "Could not read a stored vector from the index. The index may "
                "be damaged. Rebuild it with `python indexing.py --rebuild`."
            ) from exc
        self._stored_dimension_checked = True
        return self._stored_dimension

    def _check_metadata(
        self,
        collection,
        service: EmbeddingService,
        stored_dimension: int | None,
    ) -> None:
        if self._metadata_checked or not self.check_index_metadata:
            return
        record = read_index_metadata(self.vectorstore_dir)
        if record is not None:
            describes_this_index = (
                record.get("collection") == self.collection_name
                and _same_index_dir(record.get("index_dir"), self.index_dir)
            )
            if describes_this_index:
                check_metadata_matches(
                    record,
                    embedding_model=service.model,
                    embedding_dimension=stored_dimension,
                    collection_name=self.collection_name,
                )
        self._metadata_checked = True

    # -- public API --------------------------------------------------------

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Find chunks that are semantically close to ``query``.

        Raises:
            ValueError: For an invalid query, result count, score threshold
                or filter.
            MissingAPIKeyError: When real embeddings are used without a key.
            EmbeddingError: When the embedding provider fails.
            EmbeddingDimensionError: When query and stored vector sizes differ.
            IndexMetadataError: When index metadata contradicts the store.
            SemanticRetrieverError: When the index is missing or damaged.
        """
        started = time.perf_counter()
        cleaned = validate_query(query)
        limit = validate_top_k(top_k, max_top_k=self.max_top_k)
        clean_filters = validate_filter(filters)
        threshold = (
            self.min_score
            if min_score is None
            else validate_min_score(min_score)
        )

        result = RetrieverResult(
            query=cleaned,
            strategy=self.strategy,
            top_k=limit,
            filters=clean_filters,
            min_score=threshold,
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
            raise SemanticRetrieverError(
                "Could not read the vector index. Rebuild it with "
                "`python indexing.py --rebuild`, then try again."
            ) from exc

        if total == 0:
            result.reason = (
                "The vector index is empty. Run `python indexing.py` to build it."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        service = self._embedding_service()
        stored_dimension = self._read_stored_dimension(collection)
        self._check_metadata(collection, service, stored_dimension)

        try:
            vector = service.embed_query(cleaned)
        except (
            MissingAPIKeyError,
            QuotaExhaustedError,
            RateLimitError,
            EmbeddingError,
            EmbeddingDimensionError,
        ):
            raise
        except Exception as exc:
            logger.warning(
                "Query embedding failed (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc))[:300],
            )
            raise EmbeddingError(
                "Could not embed the question. Check the embedding model and "
                "the API key, then try again."
            ) from exc

        if stored_dimension is not None and len(vector) != stored_dimension:
            raise EmbeddingDimensionError(
                f"The query embedding has {len(vector)} values, but the index "
                f"stores {stored_dimension}-value vectors. Use the same "
                "embedding model that built the index."
            )

        where = build_chroma_where(clean_filters)
        candidate_count = min(max(limit * 4, limit), total)
        try:
            response = collection.query(
                query_embeddings=[list(vector)],
                n_results=candidate_count,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning(
                "Vector search failed (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc))[:300],
            )
            raise SemanticRetrieverError(
                "The vector search failed. The index may be damaged. Rebuild "
                "it with `python indexing.py --rebuild`, then try again."
            ) from exc

        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        ids = (response.get("ids") or [[]])[0]

        collected: list[RetrievalHit] = []
        for position, text in enumerate(documents):
            metadata = metadatas[position] if position < len(metadatas) else {}
            distance = (
                float(distances[position])
                if position < len(distances)
                else 2.0
            )
            row_id = (
                str(ids[position])
                if position < len(ids)
                else f"row-{position}"
            )
            collected.append(
                hit_from_metadata(
                    metadata if isinstance(metadata, Mapping) else {},
                    str(text or ""),
                    row_id,
                    1.0 - distance,
                    self.strategy,
                    distance=distance,
                )
            )

        collected.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        result.candidates_seen = len(collected)
        if collected:
            result.best_score = collected[0].score

        if not collected:
            if clean_filters:
                result.reason = (
                    "No chunks matched the metadata filter. Check the filter "
                    "values, or index the documents again."
                )
            else:
                result.reason = "The search returned no chunks."
            result.duration_seconds = time.perf_counter() - started
            return result

        unique = dedupe_hits(collected)
        good = [
            hit
            for hit in unique
            if threshold is None or hit.score >= threshold
        ][:limit]

        if not good:
            best = result.best_score if result.best_score is not None else 0.0
            result.reason = (
                "No chunk was close enough to the question. "
                f"Best score {best:.2f} is below the minimum "
                f"{threshold:.2f}. Try a more specific question, or lower "
                "min_score."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        result.hits = good
        result.duration_seconds = time.perf_counter() - started
        logger.debug(
            "Semantic retrieval finished (hits=%d, candidates=%d, duration_ms=%.2f)",
            len(good),
            result.candidates_seen,
            result.duration_seconds * 1000,
        )
        return result


__all__ = [
    "SemanticRetriever",
    "SemanticRetrieverError",
]
