"""BM25 keyword retrieval in pure Python.

The scorer is Okapi BM25:

    score(D, Q) = sum over q in Q of
        IDF(q) * (tf(q, D) * (k1 + 1)) /
        (tf(q, D) + k1 * (1 - b + b * |D| / avgdl))

where ``IDF(q) = ln(1 + (N - n(q) + 0.5) / (n(q) + 0.5))``. This form is
always non-negative. ``k1`` controls term-frequency saturation and ``b``
controls length normalization.

The index is built once and reused for every query. Posting lists hold only
the documents that contain a query term, so scoring does not scan the whole
corpus for each word.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.config import DEFAULT_OUTPUT_FILE, DEFAULT_TOP_K
from src.indexing import ChunkFile, read_chunks
from src.retrievers.base import (
    MAX_TOP_K,
    BaseRetriever,
    RetrievalHit,
    RetrieverResult,
    dedupe_hits,
    hit_from_record,
    metadata_matches,
    normalize_chunk_record,
    validate_number,
    validate_query,
    validate_top_k,
)
from src.vector_store import validate_filter

logger = logging.getLogger(__name__)

DEFAULT_K1 = 1.5
"""Term-frequency saturation parameter for Okapi BM25."""

DEFAULT_B = 0.75
"""Document-length normalization parameter, between 0 and 1."""

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.ASCII)
"""ASCII word tokens after lower-casing. Commands, numbers and names match."""


def tokenize(text: str) -> list[str]:
    """Tokenize text and queries in the same way.

    Lower-cases the text, then takes runs of ASCII letters and digits. For
    example ``"AWS EC2 uses t3.micro"`` gives ``["aws", "ec2", "uses", "t3",
    "micro"]``.
    """
    if not isinstance(text, str):
        raise ValueError("Text to tokenize must be text.")
    return _TOKEN_RE.findall(text.lower())


def validate_bm25_params(k1: Any, b: Any) -> tuple[float, float]:
    """Validate ``k1`` and ``b`` for Okapi BM25."""
    k1_value = validate_number(k1, "k1", minimum=0.0)
    b_value = validate_number(b, "b", minimum=0.0, maximum=1.0)
    return k1_value, b_value


@dataclass
class BM25Index:
    """An in-memory Okapi BM25 index built from normalized chunk records.

    The same object is reused for all queries. Call :meth:`search` or
    :meth:`rank_tokens` to score a query.
    """

    records: Sequence[Mapping[str, Any]]
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    documents: list[dict[str, Any]] = field(init=False, default_factory=list)
    duplicates_removed: int = field(init=False, default=0)
    document_frequency: dict[str, int] = field(init=False, default_factory=dict)
    idf: dict[str, float] = field(init=False, default_factory=dict)
    postings: dict[str, list[tuple[int, int]]] = field(
        init=False, default_factory=dict
    )
    doc_lengths: list[int] = field(init=False, default_factory=list)
    average_document_length: float = field(init=False, default=0.0)
    vocabulary_size: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.k1, self.b = validate_bm25_params(self.k1, self.b)
        self.documents, self.duplicates_removed = _prepare_documents(self.records)
        self._build()

    def _build(self) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        document_frequency: Counter[str] = Counter()
        lengths: list[int] = []

        for doc_index, document in enumerate(self.documents):
            tokens = tokenize(document["text"])
            term_counts = Counter(tokens)
            lengths.append(len(tokens))
            for term, count in term_counts.items():
                postings[term].append((doc_index, count))
                document_frequency[term] += 1

        total_docs = len(self.documents)
        self.doc_lengths = lengths
        self.average_document_length = (
            sum(lengths) / total_docs if total_docs else 0.0
        )
        self.postings = dict(postings)
        self.document_frequency = dict(document_frequency)
        self.vocabulary_size = len(document_frequency)
        # Non-negative Okapi BM25 IDF variant.
        self.idf = {
            term: math.log(
                1.0 + (total_docs - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    @property
    def document_count(self) -> int:
        return len(self.documents)

    def score_tokens(self, query_tokens: Iterable[str]) -> dict[int, float]:
        """Return ``{document_index: score}`` for matching documents only."""
        if not self.documents:
            return {}
        scores: dict[int, float] = defaultdict(float)
        average_length = self.average_document_length or 1.0
        k1 = self.k1
        b = self.b

        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_index, frequency in self.postings.get(term, ()):
                doc_length = self.doc_lengths[doc_index]
                denominator = frequency + k1 * (
                    1.0 - b + b * doc_length / average_length
                )
                if denominator <= 0:  # pragma: no cover - guarded by params
                    continue
                scores[doc_index] += (
                    idf * (frequency * (k1 + 1.0)) / denominator
                )
        return dict(scores)

    def rank_tokens(
        self,
        query_tokens: Iterable[str],
        limit: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return ``(document_index, score)`` pairs, best first."""
        tokens = list(query_tokens)
        scores = self.score_tokens(tokens)
        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self.documents[item[0]]["chunk_id"]),
        )
        return ranked if limit is None else ranked[:limit]

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievalHit]:
        """Search the BM25 index and return ranked hits."""
        cleaned = validate_query(query)
        limit = validate_top_k(top_k)
        started = time.perf_counter()
        ranked = self.rank_tokens(tokenize(cleaned), limit=limit)
        hits = [
            hit_from_record(self.documents[index], score, "keyword")
            for index, score in ranked
        ]
        logger.debug(
            "BM25 index search finished in %.2f ms (hits=%d, vocab=%d)",
            (time.perf_counter() - started) * 1000,
            len(hits),
            self.vocabulary_size,
        )
        return hits


def _prepare_documents(
    records: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Normalize records and remove duplicate chunk IDs or duplicate texts."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("BM25 needs a list of chunk records.")

    documents: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_texts: set[tuple[str, str]] = set()
    duplicates = 0

    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"Chunk record {position} must be a mapping.")
        try:
            normalized = normalize_chunk_record(record)
        except ValueError as exc:
            raise ValueError(f"Chunk record {position}: {exc}") from exc

        text_key = (normalized["source"], normalized["text"].strip())
        if normalized["chunk_id"] in seen_ids or text_key in seen_texts:
            duplicates += 1
            continue
        seen_ids.add(normalized["chunk_id"])
        seen_texts.add(text_key)
        documents.append(normalized)

    return documents, duplicates


class BM25Retriever(BaseRetriever):
    """Keyword retrieval with a reusable Okapi BM25 index.

    Args:
        chunks: Optional chunk records, or a path to a JSONL chunks file.
            When ``None``, the file at ``chunks_path`` is read through the
            existing Week 1/Stage 2 reader.
        chunks_path: JSONL chunks file used when ``chunks`` is ``None``.
        k1: BM25 term-frequency saturation, ``0`` or greater.
        b: BM25 length normalization, between ``0`` and ``1``.
        min_score: Minimum BM25 score, ``0`` or greater.
        max_top_k: Largest accepted result count.

    Example:
        >>> retriever = BM25Retriever()
        >>> result = retriever.retrieve("Docker containers", top_k=3)
    """

    strategy = "keyword"

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]] | Path | str | None = None,
        *,
        chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        min_score: float = 0.0,
        max_top_k: int = MAX_TOP_K,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.min_score = validate_number(min_score, "min_score", minimum=0.0)
        self.max_top_k = max_top_k
        self._source: Sequence[Mapping[str, Any]] | Path | str | None = chunks

        started = time.perf_counter()
        chunk_file: ChunkFile | None = None
        if chunks is None:
            chunk_file = read_chunks(self.chunks_path)
            records: Sequence[Mapping[str, Any]] = chunk_file.records
        elif isinstance(chunks, (str, Path)):
            self.chunks_path = Path(chunks)
            chunk_file = read_chunks(self.chunks_path)
            records = chunk_file.records
        else:
            records = chunks

        self.index = BM25Index(records, k1=k1, b=b)
        self.build_time_seconds = time.perf_counter() - started
        self.chunks_sha256 = chunk_file.sha256 if chunk_file else ""
        self.chunks_problems = list(chunk_file.problems) if chunk_file else []
        logger.debug(
            "BM25 index built in %.2f ms (documents=%d, vocab=%d, duplicates=%d)",
            self.build_time_seconds * 1000,
            self.index.document_count,
            self.index.vocabulary_size,
            self.index.duplicates_removed,
        )

    @property
    def document_count(self) -> int:
        return self.index.document_count

    @property
    def vocabulary_size(self) -> int:
        return self.index.vocabulary_size

    @property
    def duplicates_removed(self) -> int:
        return self.index.duplicates_removed

    def retrieve(
        self,
        query: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> RetrieverResult:
        """Search chunks by BM25 keyword relevance.

        ``query`` is required and must contain at least one word. Optional
        metadata ``filters`` are validated with the shared allowlist and
        applied to the matching chunks.
        """
        started = time.perf_counter()
        cleaned = validate_query(query)
        limit = validate_top_k(top_k, max_top_k=self.max_top_k)
        clean_filters = validate_filter(filters)
        threshold = (
            self.min_score
            if min_score is None
            else validate_number(min_score, "min_score", minimum=0.0)
        )

        result = RetrieverResult(
            query=cleaned,
            strategy=self.strategy,
            top_k=limit,
            filters=clean_filters,
            min_score=threshold,
        )

        if not self.index.documents:
            result.reason = (
                "The keyword index is empty. Build the chunks file first, "
                "then create the BM25 index again."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        query_tokens = tokenize(cleaned)
        if not query_tokens:
            result.reason = (
                "The query has no searchable words. Use words such as "
                "docker, kubernetes, aws, linux or terraform."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        ranked = self.index.rank_tokens(query_tokens)
        result.candidates_seen = len(ranked)
        if not ranked:
            result.reason = (
                "No chunk matched the query terms. Try different words, or "
                "use the semantic retriever."
            )
            result.duration_seconds = time.perf_counter() - started
            return result

        result.best_score = ranked[0][1]
        collected: list[RetrievalHit] = []
        for index, score in ranked:
            if score < threshold:
                continue
            document = self.index.documents[index]
            if clean_filters and not metadata_matches(
                document["metadata"], clean_filters
            ):
                continue
            collected.append(hit_from_record(document, score, self.strategy))

        hits = dedupe_hits(collected, limit)
        if not hits:
            if clean_filters:
                result.reason = (
                    "No chunk matched both the query terms and the metadata "
                    "filter. Check the filter values or try other words."
                )
            else:
                result.reason = (
                    "No chunk reached the minimum BM25 score "
                    f"({threshold:.2f}). Try different words or lower "
                    "min_score."
                )
            result.duration_seconds = time.perf_counter() - started
            return result

        result.hits = hits
        result.duration_seconds = time.perf_counter() - started
        logger.debug(
            "BM25 retrieval finished (hits=%d, candidates=%d, duration_ms=%.2f)",
            len(hits),
            result.candidates_seen,
            result.duration_seconds * 1000,
        )
        return result


__all__ = [
    "BM25Index",
    "BM25Retriever",
    "DEFAULT_B",
    "DEFAULT_K1",
    "tokenize",
    "validate_bm25_params",
]
