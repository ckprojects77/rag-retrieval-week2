"""Offline tests for hybrid BM25 and semantic retrieval with RRF."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.embeddings import EmbeddingError
from src.retrievers import (
    BM25Retriever,
    HybridRetriever,
    HybridRetrieverError,
    RetrievalHit,
    RetrieverResult,
    SemanticRetriever,
    create_retriever,
    rrf_score,
)
from src.retrievers.hybrid import validate_rrf_k, validate_weights
from src.vector_store import (
    InvalidFilterError,
    clear_vector_store_cache,
)
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import HashEmbeddings

SECRET = "AIzaSyVerySecretKey1234567890"


class StaticRetriever:
    """Stub retriever that returns fixed hits, records calls or raises."""

    def __init__(self, hits=None, *, error=None, result=None, reason=None):
        self.hits = list(hits or [])
        self.error = error
        self.result = result
        self.reason = reason
        self.calls: list[dict] = []

    def retrieve(self, query=None, top_k=4, filters=None, **kwargs):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "filters": filters,
                **kwargs,
            }
        )
        if self.error is not None:
            raise self.error
        if self.result is not None or self.reason is not None:
            return self.result or RetrieverResult(
                query=query or "",
                strategy="stub",
                top_k=top_k,
                filters=filters,
                reason=self.reason,
            )
        return RetrieverResult(
            query=query or "",
            strategy="stub",
            top_k=top_k,
            filters=filters,
            hits=list(self.hits),
        )


def make_hit(
    chunk_id: str,
    score: float,
    *,
    text: str | None = None,
    source: str = "doc.md",
    metadata: dict | None = None,
) -> RetrievalHit:
    meta = {"chunk_id": chunk_id, "source": source, "category": "devops"}
    if metadata:
        meta.update(metadata)
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text or f"text for {chunk_id}",
        source=source,
        score=score,
        strategy="stub",
        metadata=meta,
        source_path=f"data/devops/{source}",
        heading_path="Heading > Section",
        category="devops",
    )


@pytest.fixture(scope="module")
def hybrid_index(tmp_path_factory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("hybrid")
    index_dir, _, _ = build_temp_index(
        tmp, records=topic_records(), dim=64
    )
    return tmp, index_dir


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


# -- RRF mathematics --------------------------------------------------------


def test_rrf_score_formula() -> None:
    assert rrf_score(1, 60, 1.0) == pytest.approx(1 / 61)
    assert rrf_score(2, 60, 1.0) == pytest.approx(1 / 62)
    assert rrf_score(5, 10, 2.0) == pytest.approx(2 / 15)
    assert rrf_score(2, 0, 1.0) == pytest.approx(0.5)
    assert rrf_score(1, 60, 0.0) == 0.0


@pytest.mark.parametrize("rank", [0, -1, 1.5, True, "1", None])
def test_rrf_score_rejects_invalid_rank(rank) -> None:
    with pytest.raises(ValueError, match="rank"):
        rrf_score(rank)


@pytest.mark.parametrize("rrf_k", [-1, float("nan"), float("inf"), "60", True])
def test_rrf_score_rejects_invalid_k(rrf_k) -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        rrf_score(1, rrf_k)


@pytest.mark.parametrize("weight", [-1, float("nan"), "1", True])
def test_rrf_score_rejects_invalid_weight(weight) -> None:
    with pytest.raises(ValueError, match="weight"):
        rrf_score(1, 60, weight)


def test_hybrid_weighted_rrf_scores_and_merge_order() -> None:
    keyword = StaticRetriever(
        [make_hit("a", 4.0), make_hit("b", 3.0), make_hit("c", 2.0)]
    )
    semantic = StaticRetriever([make_hit("b", 0.9), make_hit("d", 0.8)])
    retriever = HybridRetriever(
        keyword,
        semantic,
        keyword_weight=1.0,
        semantic_weight=1.0,
        rrf_k=60,
        min_score=0.0,
    )

    result = retriever.retrieve("docker containers", top_k=4)

    assert result.strategy == "hybrid"
    assert [hit.chunk_id for hit in result.hits] == ["b", "a", "d", "c"]
    scores = {hit.chunk_id: hit.score for hit in result.hits}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert scores["c"] == pytest.approx(1 / 63)
    assert result.scores == sorted(result.scores, reverse=True)
    assert result.candidates_seen == 4
    assert result.best_score == pytest.approx(scores["b"])

    merged_b = result.hits[0]
    assert merged_b.components["keyword_rank"] == 2
    assert merged_b.components["keyword_score"] == pytest.approx(3.0)
    assert merged_b.components["semantic_rank"] == 1
    assert merged_b.components["semantic_score"] == pytest.approx(0.9)
    assert merged_b.components["keyword_contribution"] == pytest.approx(1 / 62)
    assert merged_b.components["semantic_contribution"] == pytest.approx(1 / 61)
    assert merged_b.source == "doc.md"
    assert merged_b.metadata["chunk_id"] == "b"
    assert merged_b.strategy == "hybrid"


def test_hybrid_custom_weights_and_rrf_k() -> None:
    keyword = StaticRetriever(
        [make_hit("a", 4.0), make_hit("b", 3.0), make_hit("c", 2.0)]
    )
    semantic = StaticRetriever([make_hit("b", 0.9), make_hit("d", 0.8)])
    retriever = HybridRetriever(
        keyword,
        semantic,
        keyword_weight=2.0,
        semantic_weight=0.5,
        rrf_k=10,
        min_score=0.0,
    )

    result = retriever.retrieve("docker containers", top_k=4)

    assert [hit.chunk_id for hit in result.hits] == ["b", "a", "c", "d"]
    scores = {hit.chunk_id: hit.score for hit in result.hits}
    assert scores["b"] == pytest.approx(2 / 12 + 0.5 / 11)
    assert scores["a"] == pytest.approx(2 / 11)
    assert scores["c"] == pytest.approx(2 / 13)
    assert scores["d"] == pytest.approx(0.5 / 12)
    assert result.details["keyword_weight"] == 2.0
    assert result.details["semantic_weight"] == 0.5
    assert result.details["rrf_k"] == 10.0


def test_hybrid_per_call_weights_and_k_override_defaults() -> None:
    keyword = StaticRetriever(
        [make_hit("a", 4.0), make_hit("b", 3.0), make_hit("c", 2.0)]
    )
    semantic = StaticRetriever([make_hit("b", 0.9), make_hit("d", 0.8)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    result = retriever.retrieve(
        "docker containers",
        top_k=4,
        keyword_weight=2.0,
        semantic_weight=0.5,
        rrf_k=10,
    )

    assert [hit.chunk_id for hit in result.hits] == ["b", "a", "c", "d"]
    assert result.details["keyword_weight"] == 2.0
    assert result.details["semantic_weight"] == 0.5
    assert result.details["rrf_k"] == 10.0


def test_equal_fused_scores_use_stable_chunk_id_tie_break() -> None:
    keyword = StaticRetriever([make_hit("b", 4.0)])
    semantic = StaticRetriever([make_hit("a", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    first = retriever.retrieve("docker", top_k=2)
    second = retriever.retrieve("docker", top_k=2)

    assert [hit.chunk_id for hit in first.hits] == ["a", "b"]
    assert [hit.chunk_id for hit in second.hits] == ["a", "b"]
    assert first.hits[0].score == pytest.approx(first.hits[1].score)


# -- duplicates, metadata and empty results ---------------------------------


def test_duplicate_chunk_ids_are_removed_and_merged() -> None:
    keyword = StaticRetriever(
        [make_hit("a", 4.0), make_hit("a", 1.0), make_hit("b", 2.0)]
    )
    semantic = StaticRetriever([make_hit("a", 0.9), make_hit("b", 0.5)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    result = retriever.retrieve("docker", top_k=5)

    assert [hit.chunk_id for hit in result.hits] == ["a", "b"]
    assert result.candidates_seen == 2
    assert result.details["duplicates_removed"] == 1
    merged_a = result.hits[0]
    assert merged_a.components["keyword_rank"] == 1
    assert merged_a.components["semantic_rank"] == 1


def test_same_text_with_different_chunk_ids_is_not_merged() -> None:
    keyword = StaticRetriever([make_hit("a", 4.0, text="same text")])
    semantic = StaticRetriever([make_hit("b", 0.9, text="same text")])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    result = retriever.retrieve("docker", top_k=5)

    assert {hit.chunk_id for hit in result.hits} == {"a", "b"}
    assert len(result.hits) == 2


def test_metadata_is_merged_and_preserved() -> None:
    keyword = StaticRetriever(
        [
            make_hit(
                "a",
                4.0,
                source="docker.md",
                metadata={"title": "Docker", "category": "devops"},
            )
        ]
    )
    semantic = StaticRetriever(
        [
            make_hit(
                "a",
                0.9,
                source="docker.md",
                metadata={
                    "title": "Semantic title",
                    "file_type": "markdown",
                    "category": "devops",
                },
            )
        ]
    )
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    hit = retriever.retrieve("docker", top_k=1).hits[0]

    assert hit.chunk_id == "a"
    assert hit.source == "docker.md"
    assert hit.source_path == "data/devops/docker.md"
    assert hit.heading_path == "Heading > Section"
    assert hit.metadata["title"] == "Docker"
    assert hit.metadata["file_type"] == "markdown"
    assert hit.metadata["category"] == "devops"
    payload = hit.as_dict()
    assert payload["components"]["keyword_rank"] == 1
    assert payload["components"]["semantic_rank"] == 1


def test_component_order_is_passed_query_pool_and_filters() -> None:
    keyword = StaticRetriever([make_hit("a", 4.0)])
    semantic = StaticRetriever([make_hit("a", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    retriever.retrieve(
        "docker containers",
        top_k=3,
        filters={"category": "cloud"},
        candidate_k=7,
    )

    assert keyword.calls[0]["query"] == "docker containers"
    assert keyword.calls[0]["top_k"] == 7
    assert keyword.calls[0]["filters"] == {"category": "cloud"}
    assert "min_score" not in keyword.calls[0]
    assert semantic.calls[0]["query"] == "docker containers"
    assert semantic.calls[0]["top_k"] == 7
    assert semantic.calls[0]["filters"] == {"category": "cloud"}
    assert semantic.calls[0]["min_score"] == 0.0


def test_zero_weight_skips_the_unused_retriever() -> None:
    keyword = StaticRetriever([make_hit("a", 4.0)])
    semantic = StaticRetriever(error=AssertionError("semantic must not run"))
    keyword_only = HybridRetriever(
        keyword,
        semantic,
        keyword_weight=1.0,
        semantic_weight=0.0,
        min_score=0.0,
    )

    result = keyword_only.retrieve("docker", top_k=2)

    assert [hit.chunk_id for hit in result.hits] == ["a"]
    assert semantic.calls == []
    assert keyword.calls
    assert result.partial is False

    keyword_off = StaticRetriever(error=AssertionError("keyword must not run"))
    semantic_only = StaticRetriever([make_hit("b", 0.9)])
    hybrid = HybridRetriever(
        keyword_off,
        semantic_only,
        keyword_weight=0.0,
        semantic_weight=1.0,
        min_score=0.0,
    )

    other = hybrid.retrieve("docker", top_k=2)

    assert [hit.chunk_id for hit in other.hits] == ["b"]
    assert keyword_off.calls == []
    assert semantic_only.calls


def test_both_retrievers_empty_returns_a_reason_without_failure() -> None:
    keyword = StaticRetriever(reason="No keyword match.")
    semantic = StaticRetriever(reason="No semantic match.")
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    result = retriever.retrieve("quantum black holes", top_k=3)

    assert not result.has_results
    assert result.partial is False
    assert result.warnings == []
    assert result.details["failed_strategies"] == []
    assert result.reason and "No chunk matched" in result.reason


def test_one_empty_and_one_healthy_is_not_partial() -> None:
    keyword = StaticRetriever(reason="No keyword match.")
    semantic = StaticRetriever([make_hit("b", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    result = retriever.retrieve("docker", top_k=2)

    assert [hit.chunk_id for hit in result.hits] == ["b"]
    assert result.partial is False
    assert result.warnings == []
    assert result.hits[0].components["keyword_rank"] is None


# -- failures ---------------------------------------------------------------


def test_keyword_failure_raises_and_redacts_secret(caplog) -> None:
    keyword = StaticRetriever(error=RuntimeError(f"boom with {SECRET}"))
    semantic = StaticRetriever([make_hit("b", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(HybridRetrieverError) as info:
        retriever.retrieve("docker", top_k=2)

    message = str(info.value)
    assert "keyword retriever failed" in message
    assert SECRET not in message
    assert "[redacted]" in message
    assert isinstance(info.value.__cause__, RuntimeError)
    assert all(SECRET not in record.getMessage() for record in caplog.records)


def test_semantic_failure_raises_by_default() -> None:
    keyword = StaticRetriever([make_hit("a", 4.0)])
    semantic = StaticRetriever(error=RuntimeError("semantic broke"))
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(HybridRetrieverError) as info:
        retriever.retrieve("docker", top_k=2)

    assert "semantic retriever failed" in str(info.value)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_one_failure_can_be_explicit_partial_with_warning(caplog) -> None:
    keyword = StaticRetriever(error=RuntimeError(f"boom with {SECRET}"))
    semantic = StaticRetriever([make_hit("b", 0.9), make_hit("d", 0.8)])
    retriever = HybridRetriever(
        keyword, semantic, min_score=0.0, allow_partial=True
    )

    result = retriever.retrieve("docker", top_k=2)

    assert result.partial is True
    assert [hit.chunk_id for hit in result.hits] == ["b", "d"]
    assert len(result.warnings) == 1
    assert "keyword retriever failed" in result.warnings[0]
    assert SECRET not in result.warnings[0]
    assert result.details["failed_strategies"] == ["keyword"]
    assert all(hit.strategy == "hybrid" for hit in result.hits)
    assert all(
        hit.components["keyword_rank"] is None for hit in result.hits
    )
    assert result.hits[0].components["semantic_rank"] == 1
    payload = result.as_dict()
    assert payload["partial"] is True
    assert payload["warnings"] == result.warnings
    assert payload["details"]["failed_strategies"] == ["keyword"]
    assert all(SECRET not in record.getMessage() for record in caplog.records)


def test_per_call_allow_partial_overrides_default() -> None:
    keyword = StaticRetriever(error=RuntimeError("boom"))
    semantic = StaticRetriever([make_hit("b", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(HybridRetrieverError):
        retriever.retrieve("docker", top_k=2)

    result = retriever.retrieve("docker", top_k=2, allow_partial=True)

    assert result.partial is True
    assert [hit.chunk_id for hit in result.hits] == ["b"]


def test_both_failures_raise_even_with_allow_partial() -> None:
    keyword = StaticRetriever(error=RuntimeError(f"kw {SECRET}"))
    semantic = StaticRetriever(error=ValueError("sem broke"))
    retriever = HybridRetriever(
        keyword, semantic, min_score=0.0, allow_partial=True
    )

    with pytest.raises(HybridRetrieverError) as info:
        retriever.retrieve("docker", top_k=2)

    message = str(info.value)
    assert "All active retrievers failed" in message
    assert "keyword" in message and "semantic" in message
    assert SECRET not in message
    assert isinstance(info.value.__cause__, RuntimeError)


def test_invalid_component_result_is_handled() -> None:
    keyword = StaticRetriever(result="not a result")
    semantic = StaticRetriever([make_hit("b", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(HybridRetrieverError, match="keyword retriever failed"):
        retriever.retrieve("docker", top_k=2)

    partial = HybridRetriever(
        keyword, semantic, min_score=0.0, allow_partial=True
    ).retrieve("docker", top_k=2)
    assert partial.partial is True
    assert partial.details["failed_strategies"] == ["keyword"]
    assert [hit.chunk_id for hit in partial.hits] == ["b"]


def test_hit_without_chunk_id_is_rejected() -> None:
    keyword = StaticRetriever([make_hit("", 4.0)])
    semantic = StaticRetriever([make_hit("b", 0.9)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(HybridRetrieverError, match="chunk_id"):
        retriever.retrieve("docker", top_k=2)


# -- validation -------------------------------------------------------------


@pytest.mark.parametrize(
    ("keyword_weight", "semantic_weight", "match"),
    [
        (-1.0, 1.0, "keyword_weight"),
        (1.0, -1.0, "semantic_weight"),
        (float("nan"), 1.0, "keyword_weight"),
        (1.0, float("inf"), "semantic_weight"),
        ("1", 1.0, "keyword_weight"),
        (True, 1.0, "keyword_weight"),
        (0.0, 0.0, "cannot both be 0"),
        (0, 0, "cannot both be 0"),
    ],
)
def test_invalid_weights_are_rejected(keyword_weight, semantic_weight, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_weights(keyword_weight, semantic_weight)
    with pytest.raises(ValueError, match=match):
        HybridRetriever(
            keyword_weight=keyword_weight, semantic_weight=semantic_weight
        )


@pytest.mark.parametrize(
    "rrf_k", [-1, float("nan"), float("inf"), "60", True, None]
)
def test_invalid_rrf_k_is_rejected(rrf_k) -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        validate_rrf_k(rrf_k)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(rrf_k=rrf_k)


def test_invalid_per_call_weights_and_k_are_rejected() -> None:
    retriever = HybridRetriever(
        StaticRetriever([make_hit("a", 1.0)]),
        StaticRetriever([make_hit("a", 0.5)]),
        min_score=0.0,
    )

    with pytest.raises(ValueError, match="keyword_weight"):
        retriever.retrieve("docker", keyword_weight=-1)
    with pytest.raises(ValueError, match="rrf_k"):
        retriever.retrieve("docker", rrf_k=-1)
    with pytest.raises(ValueError, match="cannot both be 0"):
        retriever.retrieve(
            "docker", keyword_weight=0.0, semantic_weight=0.0
        )


def test_invalid_allow_partial_is_rejected() -> None:
    with pytest.raises(ValueError, match="allow_partial"):
        HybridRetriever(allow_partial="yes")
    retriever = HybridRetriever(
        StaticRetriever([make_hit("a", 1.0)]),
        StaticRetriever([make_hit("a", 0.5)]),
        min_score=0.0,
    )
    with pytest.raises(ValueError, match="allow_partial"):
        retriever.retrieve("docker", allow_partial=1)


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True, None])
def test_invalid_top_k_is_rejected(top_k) -> None:
    retriever = HybridRetriever(
        StaticRetriever([make_hit("a", 1.0)]),
        StaticRetriever([make_hit("a", 0.5)]),
        min_score=0.0,
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("docker", top_k=top_k)


def test_invalid_candidate_k_is_rejected() -> None:
    retriever = HybridRetriever(
        StaticRetriever([make_hit("a", 1.0)]),
        StaticRetriever([make_hit("a", 0.5)]),
        min_score=0.0,
    )

    for value in (0, -1, 101, "5", True):
        with pytest.raises(ValueError, match="candidate_k"):
            HybridRetriever(candidate_k=value)
    with pytest.raises(ValueError, match="candidate_k"):
        retriever.retrieve("docker", top_k=4, candidate_k=3)


@pytest.mark.parametrize("min_score", [1.5, -1.5, float("nan"), "0.5", True])
def test_invalid_min_score_is_rejected(min_score) -> None:
    with pytest.raises(ValueError, match="min_score"):
        HybridRetriever(min_score=min_score)
    retriever = HybridRetriever(
        StaticRetriever([make_hit("a", 1.0)]),
        StaticRetriever([make_hit("a", 0.5)]),
        min_score=0.0,
    )
    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("docker", min_score=min_score)
    with pytest.raises(ValueError, match="min_score"):
        HybridRetriever(min_score=None)


@pytest.mark.parametrize("query", ["", "   ", "???", None, 12, "a" * 1001])
def test_invalid_query_is_rejected(query) -> None:
    keyword = StaticRetriever([make_hit("a", 1.0)])
    semantic = StaticRetriever([make_hit("a", 0.5)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(ValueError):
        retriever.retrieve(query)

    assert keyword.calls == []
    assert semantic.calls == []


def test_invalid_filter_is_rejected_before_retrieval() -> None:
    keyword = StaticRetriever([make_hit("a", 1.0)])
    semantic = StaticRetriever([make_hit("a", 0.5)])
    retriever = HybridRetriever(keyword, semantic, min_score=0.0)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve("docker", filters={"unknown_field": "x"})
    with pytest.raises(InvalidFilterError):
        retriever.retrieve("docker", filters={"$where": "true"})

    assert keyword.calls == []
    assert semantic.calls == []


# -- real components on a temporary ChromaDB index --------------------------


def make_real_hybrid(
    tmp: Path,
    index_dir: Path,
    *,
    embeddings=None,
    chunks=None,
    chunks_path=None,
    **kwargs,
) -> HybridRetriever:
    return HybridRetriever(
        chunks=topic_records() if chunks is None else chunks,
        chunks_path=chunks_path or (tmp / "missing-chunks.jsonl"),
        embeddings=embeddings if embeddings is not None else HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        min_score=0.0,
        **kwargs,
    )


def test_real_hybrid_retrieval_merges_both_retrievers(hybrid_index) -> None:
    tmp, index_dir = hybrid_index
    retriever = make_real_hybrid(tmp, index_dir)

    result = retriever.retrieve("docker containers", top_k=4)

    assert result.strategy == "hybrid"
    assert result.has_results
    assert result.hits[0].chunk_id == "docker::0000"
    assert result.hits[0].components["keyword_rank"] is not None
    assert result.hits[0].components["semantic_rank"] is not None
    assert result.hits[0].source == "docker.md"
    assert result.hits[0].metadata["source"] == "docker.md"
    assert result.hits[0].metadata["category"] == "devops"
    assert len({hit.chunk_id for hit in result.hits}) == len(result.hits)
    assert result.scores == sorted(result.scores, reverse=True)
    assert result.partial is False
    assert result.warnings == []
    assert result.details["keyword_weight"] == 1.0
    assert result.details["semantic_weight"] == 1.0
    assert result.details["rrf_k"] == 60.0
    assert all(hit.strategy == "hybrid" for hit in result.hits)


def test_real_hybrid_applies_filters_to_both_retrievers(hybrid_index) -> None:
    tmp, index_dir = hybrid_index
    retriever = make_real_hybrid(tmp, index_dir)

    result = retriever.retrieve(
        "AWS EC2 security group", top_k=3, filters={"category": "cloud"}
    )

    assert result.hits
    assert all(hit.category == "cloud" for hit in result.hits)
    first = result.hits[0]
    assert first.chunk_id == "aws_ec2::0000"
    assert first.source == "aws_services.md"
    assert first.components["keyword_rank"] is not None
    assert first.components["semantic_rank"] is not None


def test_real_hybrid_reuses_embeddings_and_bm25_index(hybrid_index) -> None:
    tmp, index_dir = hybrid_index
    embeddings = HashEmbeddings(dim=64)
    retriever = make_real_hybrid(tmp, index_dir, embeddings=embeddings)

    first = retriever.retrieve("docker containers", top_k=3)
    keyword_retriever = retriever._keyword_retriever
    index_before = keyword_retriever.index
    second = retriever.retrieve("docker containers", top_k=3)

    assert embeddings.query_calls == ["docker containers"]
    assert retriever._keyword_retriever is keyword_retriever
    assert keyword_retriever.index is index_before
    assert [h.chunk_id for h in first.hits] == [h.chunk_id for h in second.hits]


def test_real_hybrid_missing_index_raises_or_degrades_explicitly(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing-index"
    strict = make_real_hybrid(
        tmp_path, missing, allow_partial=False
    )

    with pytest.raises(HybridRetrieverError) as info:
        strict.retrieve("docker containers", top_k=3)

    assert "semantic retriever failed" in str(info.value)
    assert isinstance(info.value.__cause__, Exception)
    assert not missing.exists()

    partial = make_real_hybrid(
        tmp_path, missing, allow_partial=True
    ).retrieve("docker containers", top_k=3)

    assert partial.partial is True
    assert partial.details["failed_strategies"] == ["semantic"]
    assert partial.warnings and "semantic retriever failed" in partial.warnings[0]
    assert partial.has_results
    assert partial.hits[0].chunk_id == "docker::0000"
    assert all(hit.components["semantic_rank"] is None for hit in partial.hits)


def test_real_hybrid_embedding_failure_is_safe_and_can_degrade(hybrid_index) -> None:
    tmp, index_dir = hybrid_index

    class FailingQueryEmbeddings(HashEmbeddings):
        def __init__(self) -> None:
            super().__init__(dim=64)

        def embed_query(self, text: str, **kwargs):
            self.query_calls.append(text)
            raise PermissionError(f"bad key {SECRET}")

    failing = FailingQueryEmbeddings()
    strict = make_real_hybrid(tmp, index_dir, embeddings=failing)

    with pytest.raises(HybridRetrieverError) as info:
        strict.retrieve("docker containers", top_k=3)

    assert SECRET not in str(info.value)
    assert "semantic retriever failed" in str(info.value)
    assert isinstance(info.value.__cause__, EmbeddingError)

    degraded = make_real_hybrid(
        tmp, index_dir, embeddings=FailingQueryEmbeddings(), allow_partial=True
    ).retrieve("docker containers", top_k=3)

    assert degraded.partial is True
    assert degraded.details["failed_strategies"] == ["semantic"]
    assert degraded.has_results
    assert all(SECRET not in warning for warning in degraded.warnings)


def test_real_hybrid_keyword_failure_can_degrade(hybrid_index) -> None:
    tmp, index_dir = hybrid_index
    retriever = make_real_hybrid(
        tmp,
        index_dir,
        chunks=None,
        chunks_path=tmp / "missing-chunks.jsonl",
        allow_partial=True,
    )
    retriever._chunks = None

    result = retriever.retrieve("docker containers", top_k=3)

    assert result.partial is True
    assert result.details["failed_strategies"] == ["keyword"]
    assert result.warnings and "keyword retriever failed" in result.warnings[0]
    assert result.has_results
    assert result.hits[0].components["keyword_rank"] is None


def test_factory_creates_hybrid_retriever(hybrid_index) -> None:
    tmp, index_dir = hybrid_index
    retriever = create_retriever(
        "hybrid",
        chunks=topic_records(),
        embeddings=HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        min_score=0.0,
    )

    assert isinstance(retriever, HybridRetriever)
    result = retriever.retrieve("kubernetes pods", top_k=2)
    assert result.strategy == "hybrid"
    assert result.has_results
