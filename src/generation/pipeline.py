"""End-to-end Day 5 pipeline: question -> retrieval -> context -> answer.

The pipeline connects the existing Week 2 retrieval layer to the new Day 5
generation and recommendation layers. It does not re-implement retrieval:

    question -> query processing -> RetrievalManager
             -> selected strategy -> local reranking where appropriate
             -> ContextBuilder -> TokenManager -> AnswerGenerator
             -> sources, related concepts, learning resources

Only one retrieval call is made per question. The context builder, reranker
and recommendations make no embedding or model call. The answer generator
makes one model call, and makes none when the context is empty.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.common import MissingAPIKeyError, PipelineError
from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
    has_gemini_api_key,
)
from src.embeddings import EmbeddingError, create_embeddings
from src.generation.answer_generator import (
    AnswerCitation,
    AnswerGenerator,
    GeneratedAnswer,
)
from src.generation.context_builder import ContextBuilder, ContextBundle
from src.generation.token_manager import TokenManager
from src.logging_utils import redact_secrets
from src.recommendations.learning_resources import (
    LearningResource,
    LearningResourceRecommender,
)
from src.recommendations.related_concepts import (
    RelatedConcept,
    find_related_concepts,
)
from src.retrievers import (
    MAX_TOP_K,
    LocalReranker,
    RetrievalHit,
    RetrievalManager,
    RetrieverError,
    RetrieverResult,
    normalize_strategy,
    validate_top_k,
)
from src.retrievers.query import QueryInfo, process_query
from src.vector_store import (
    validate_collection_name,
    validate_filter,
)

logger = logging.getLogger(__name__)

EMBEDDING_STRATEGIES: frozenset[str] = frozenset(
    {"semantic", "topk", "mmr", "hybrid"}
)
"""Strategies that need a question embedding."""

RERANK_STRATEGIES: tuple[str, ...] = ("semantic", "topk", "mmr", "hybrid")
"""Strategies where local reranking is applied by default."""

_MISSING_KEY_MESSAGE = (
    "The selected retrieval strategy needs a Gemini API key to embed the "
    "question. Set GEMINI_API_KEY in your .env file, or choose the BM25 or "
    "metadata strategy."
)


class _UnavailableEmbeddings:
    """Embeddings stand-in with a clear message for partial hybrid mode."""

    def __init__(self, message: str) -> None:
        self.message = message
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts):
        raise MissingAPIKeyError(self.message)

    def embed_query(self, text):
        raise MissingAPIKeyError(self.message)


@dataclass
class PipelineResult:
    """Everything produced by one pipeline run."""

    question: str
    strategy: str
    top_k: int
    filters: dict[str, Any] | None
    query_info: QueryInfo
    retrieval: RetrieverResult
    hits: list[RetrievalHit]
    reranked: bool
    context: ContextBundle
    answer: GeneratedAnswer
    citations: list[AnswerCitation]
    related_concepts: list[RelatedConcept]
    learning_resources: list[LearningResource]
    response_length: str
    custom_tokens: int | None
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    partial: bool = False
    reason: str | None = None

    @property
    def sources(self) -> list[AnswerCitation]:
        """Sources used as context, aliases for UI and reports."""
        return self.citations

    @property
    def timings_ms(self) -> dict[str, float]:
        """Stage timings in milliseconds."""
        return {
            name: round(value * 1000, 3) for name, value in self.timings.items()
        }

    @property
    def token_usage(self) -> dict[str, Any]:
        """Context, prompt and answer token estimates plus provider usage."""
        return {
            "context_tokens": self.answer.context_tokens,
            "prompt_tokens_estimate": self.answer.prompt_tokens_estimate,
            "answer_tokens_estimate": self.answer.answer_tokens_estimate,
            "max_answer_tokens": self.answer.max_answer_tokens,
            "provider_token_usage": (
                dict(self.answer.provider_token_usage)
                if self.answer.provider_token_usage
                else None
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        safe_question = (
            self.query_info.safe_for_log
            if self.query_info.has_secret
            else self.question
        )
        return {
            "question": safe_question,
            "strategy": self.strategy,
            "top_k": self.top_k,
            "filters": dict(self.filters) if self.filters else None,
            "response_length": self.response_length,
            "custom_tokens": self.custom_tokens,
            "reranked": bool(self.reranked),
            "partial": bool(self.partial),
            "reason": self.reason,
            "query": self.query_info.as_dict(),
            "retrieval": self.retrieval.as_dict(),
            "hits": [hit.as_dict() for hit in self.hits],
            "context": self.context.as_dict(),
            "answer": self.answer.as_dict(),
            "citations": [citation.as_dict() for citation in self.citations],
            "related_concepts": [
                concept.as_dict() for concept in self.related_concepts
            ],
            "learning_resources": [
                resource.as_dict() for resource in self.learning_resources
            ],
            "timings": {
                name: round(value, 6) for name, value in self.timings.items()
            },
            "timings_ms": self.timings_ms,
            "token_usage": self.token_usage,
            "warnings": list(self.warnings),
        }


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False.")
    return value


class CloudOpsPipeline:
    """One validated interface for the full Day 5 question-answering flow.

    Args:
        manager: Optional ready-made :class:`RetrievalManager`.
        embeddings: Optional embeddings object for semantic strategies. When
            ``None``, the shared Gemini embedding service is created on the
            first semantic strategy that needs it.
        reranker: Optional local reranker.
        context_builder: Optional context builder.
        token_manager: Optional token manager.
        answer_generator: Optional answer generator.
        llm: Optional chat model passed to the default answer generator.
            Tests inject a fake model here.
        learning_recommender: Optional resource recommender.
        chunks: Chunk records for BM25 and hybrid retrieval.
        chunks_path: JSONL chunks file, resolved when ``None``.
        index_dir: ChromaDB folder, resolved when ``None``.
        collection_name: ChromaDB collection name.
        vectorstore_dir: Folder with ``index_metadata.json``.
        check_index_metadata: Validate index metadata when present.
        rerank_enabled: Apply local reranking by default.
        rerank_strategies: Strategies that are reranked by default.
        hybrid_allow_partial: Let hybrid return BM25 results with a warning
            when the semantic component fails.
    """

    def __init__(
        self,
        *,
        manager: RetrievalManager | None = None,
        embeddings=None,
        reranker: LocalReranker | None = None,
        context_builder: ContextBuilder | None = None,
        token_manager: TokenManager | None = None,
        answer_generator: AnswerGenerator | None = None,
        llm=None,
        learning_recommender: LearningResourceRecommender | None = None,
        chunks: Iterable[Mapping[str, Any]] | None = None,
        chunks_path: Path | str | None = None,
        index_dir: Path | str | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        vectorstore_dir: Path | str | None = None,
        check_index_metadata: bool = True,
        rerank_enabled: bool = True,
        rerank_strategies: Iterable[str] = RERANK_STRATEGIES,
        hybrid_allow_partial: bool = True,
    ) -> None:
        self.chunks = chunks
        self.chunks_path = (
            Path(chunks_path) if chunks_path is not None else DEFAULT_OUTPUT_FILE
        )
        self.index_dir = Path(index_dir) if index_dir is not None else INDEX_DIR
        self.collection_name = validate_collection_name(collection_name)
        self.vectorstore_dir = (
            Path(vectorstore_dir)
            if vectorstore_dir is not None
            else VECTORSTORE_DIR
        )
        self.check_index_metadata = _validate_bool(
            check_index_metadata, "check_index_metadata"
        )
        self.rerank_enabled = _validate_bool(rerank_enabled, "rerank_enabled")
        self.hybrid_allow_partial = _validate_bool(
            hybrid_allow_partial, "hybrid_allow_partial"
        )
        if isinstance(rerank_strategies, (str, bytes)):
            raise ValueError(
                "rerank_strategies must be a collection of strategy names."
            )
        try:
            self.rerank_strategies = frozenset(
                normalize_strategy(name) for name in rerank_strategies
            )
        except ValueError as exc:
            raise ValueError(
                "rerank_strategies must contain valid strategy names."
            ) from exc

        self._manager_external = manager
        self._manager: RetrievalManager | None = None
        self.embeddings = embeddings
        self.reranker = reranker or LocalReranker()
        self.context_builder = context_builder or ContextBuilder()
        self.token_manager = token_manager or TokenManager()
        self.answer_generator = answer_generator or AnswerGenerator(
            llm=llm,
            token_manager=self.token_manager,
        )
        self.learning_recommender = (
            learning_recommender or LearningResourceRecommender()
        )

    @property
    def strategies(self) -> tuple[str, ...]:
        """All six selectable retrieval strategy names."""
        if self._manager_external is not None:
            return tuple(self._manager_external.strategies)
        from src.retrievers.manager import RETRIEVAL_STRATEGIES

        return RETRIEVAL_STRATEGIES

    # -- resources ---------------------------------------------------------

    def _ensure_embeddings(self, strategy: str):
        if strategy not in EMBEDDING_STRATEGIES:
            return self.embeddings
        if self.embeddings is not None:
            return self.embeddings
        if not has_gemini_api_key():
            if strategy == "hybrid" and self.hybrid_allow_partial:
                return _UnavailableEmbeddings(_MISSING_KEY_MESSAGE)
            raise MissingAPIKeyError(_MISSING_KEY_MESSAGE)
        try:
            self.embeddings = create_embeddings()
        except MissingAPIKeyError as exc:
            if strategy == "hybrid" and self.hybrid_allow_partial:
                return _UnavailableEmbeddings(_MISSING_KEY_MESSAGE)
            raise MissingAPIKeyError(_MISSING_KEY_MESSAGE) from exc
        except Exception as exc:
            safe = redact_secrets(str(exc)).strip()[:300] or type(exc).__name__
            logger.warning(
                "Embedding service could not start (%s): %s",
                type(exc).__name__,
                safe,
            )
            raise EmbeddingError(
                "Could not start the embedding service. Check the Gemini API "
                "key, the embedding model and the installed packages."
            ) from exc
        return self.embeddings

    def _get_manager(self, embeddings_for_call) -> RetrievalManager:
        if self._manager_external is not None:
            return self._manager_external
        if self._manager is None:
            self._manager = RetrievalManager(
                embeddings=embeddings_for_call,
                chunks=self.chunks,
                chunks_path=self.chunks_path,
                index_dir=self.index_dir,
                collection_name=self.collection_name,
                vectorstore_dir=self.vectorstore_dir,
                check_index_metadata=self.check_index_metadata,
            )
        else:
            self._manager.embeddings = embeddings_for_call
        return self._manager

    # -- main entry point --------------------------------------------------

    def run(
        self,
        question: str,
        *,
        strategy: str = "hybrid",
        top_k: int | None = DEFAULT_TOP_K,
        category: str | None = None,
        source: str | None = None,
        filters: Mapping[str, Any] | None = None,
        response_length: str = "medium",
        custom_tokens: int | None = None,
        rerank: bool | None = None,
    ) -> PipelineResult:
        """Run the full pipeline for one question.

        Raises:
            ValueError: For an invalid question, strategy, result count,
                filter, response length, custom token count or option.
            InvalidFilterError: For a disallowed metadata filter.
            MissingAPIKeyError: When an embedding or answer key is missing.
            RetrieverError / VectorStoreError: When retrieval fails.
            EmbeddingError: When the question embedding fails.
            GenerationError: When the answer model fails.
        """
        started = time.perf_counter()
        info = process_query(question)
        safe_query = redact_secrets(info.normalized)
        canonical = normalize_strategy(strategy)
        limit = validate_top_k(
            DEFAULT_TOP_K if top_k is None else top_k, max_top_k=MAX_TOP_K
        )
        rerank_flag = self.rerank_enabled if rerank is None else _validate_bool(
            rerank, "rerank"
        )

        base_filters = validate_filter(filters)
        combined: dict[str, Any] = dict(base_filters) if base_filters else {}
        for name, value in (("category", category), ("source", source)):
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError(f"{name} filter must be text or None.")
            stripped = value.strip()
            if stripped:
                combined[name] = stripped
        clean_filters = validate_filter(combined) if combined else None
        if canonical == "metadata" and clean_filters is None:
            raise ValueError(
                "Metadata retrieval needs a category or source filter. "
                "Choose one before asking the question."
            )

        budget = self.token_manager.budget(
            response_length,
            custom_tokens=custom_tokens,
        )
        embeddings_for_call = self._ensure_embeddings(canonical)
        manager = self._get_manager(embeddings_for_call)

        timings: dict[str, float] = {}

        retrieval_started = time.perf_counter()
        options: dict[str, Any] = {}
        if canonical == "hybrid":
            options["allow_partial"] = self.hybrid_allow_partial
        retrieval = manager.retrieve(
            safe_query,
            top_k=limit,
            filters=clean_filters,
            strategy=canonical,
            **options,
        )
        if not isinstance(retrieval, RetrieverResult):
            raise RetrieverError(
                f"The {canonical} retriever returned an unexpected result."
            )
        timings["retrieval"] = time.perf_counter() - retrieval_started

        rerank_started = time.perf_counter()
        should_rerank = (
            rerank_flag
            and canonical in self.rerank_strategies
            and len(retrieval.hits) > 1
        )
        if should_rerank:
            reranked_hits = self.reranker.rerank(
                safe_query,
                retrieval.hits,
                top_k=limit,
            )
            retrieval.hits = reranked_hits
            retrieval.best_score = (
                reranked_hits[0].score if reranked_hits else None
            )
        retrieval.details["reranked"] = bool(should_rerank)
        timings["rerank"] = time.perf_counter() - rerank_started

        context_started = time.perf_counter()
        context = self.context_builder.build(
            retrieval,
            token_budget=budget.context_token_budget,
        )
        timings["context"] = time.perf_counter() - context_started

        generation_started = time.perf_counter()
        answer = self.answer_generator.generate(
            safe_query,
            context,
            response_length=budget.length,
            custom_tokens=custom_tokens if budget.length == "custom" else None,
        )
        timings["generation"] = time.perf_counter() - generation_started

        recommendation_started = time.perf_counter()
        concepts = find_related_concepts(
            query_info=info,
            hits=retrieval.hits,
        )
        resources = self.learning_recommender.recommend(
            query_info=info,
            hits=retrieval.hits,
        )
        timings["recommendations"] = time.perf_counter() - recommendation_started

        timings["total"] = time.perf_counter() - started

        warnings: list[str] = []
        for message in (
            *retrieval.warnings,
            *context.warnings,
            *answer.warnings,
        ):
            if message not in warnings:
                warnings.append(message)

        result = PipelineResult(
            question=safe_query,
            strategy=canonical,
            top_k=limit,
            filters=clean_filters,
            query_info=info,
            retrieval=retrieval,
            hits=list(retrieval.hits),
            reranked=bool(should_rerank),
            context=context,
            answer=answer,
            citations=answer.citations,
            related_concepts=concepts,
            learning_resources=resources,
            response_length=budget.length,
            custom_tokens=(
                custom_tokens if budget.length == "custom" else None
            ),
            timings=timings,
            warnings=warnings,
            partial=bool(retrieval.partial),
            reason=retrieval.reason,
        )
        logger.debug(
            "Pipeline finished (strategy=%s, hits=%d, context_tokens=%d, "
            "answer_tokens=%d, partial=%s, duration_ms=%.2f)",
            result.strategy,
            len(result.hits),
            result.answer.context_tokens,
            result.answer.answer_tokens_estimate,
            result.partial,
            timings["total"] * 1000,
        )
        return result


def run_pipeline(question: str, **kwargs: Any) -> PipelineResult:
    """Create a default pipeline and run one question."""
    return CloudOpsPipeline().run(question, **kwargs)


__all__ = [
    "CloudOpsPipeline",
    "EMBEDDING_STRATEGIES",
    "PipelineResult",
    "RERANK_STRATEGIES",
    "run_pipeline",
]
