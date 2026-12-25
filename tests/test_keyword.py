"""Offline tests for pure-Python BM25 keyword retrieval."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.indexing import ChunksFileError
from src.retrievers import (
    BM25Index,
    BM25Retriever,
    create_retriever,
    tokenize,
)
from src.retrievers.keyword import validate_bm25_params
from src.vector_store import InvalidFilterError
from tests.retriever_helpers import topic_records
from tests.stage2_fakes import chunk_record, write_chunks


# -- matching and ranking ---------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Docker containers", "docker::0000"),
        ("AWS EC2", "aws_ec2::0000"),
        ("Kubernetes Pods", "kubernetes::0000"),
        ("Linux commands", "linux::0000"),
        ("Terraform infrastructure", "terraform::0000"),
    ],
)
def test_keyword_matches_the_expected_topic(query: str, expected: str) -> None:
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve(query, top_k=5)

    assert result.strategy == "keyword"
    assert result.has_results
    assert result.hits[0].chunk_id == expected
    assert result.scores == sorted(result.scores, reverse=True)


def test_bm25_scores_follow_the_okapi_formula() -> None:
    docs = [
        chunk_record("d1", "docker docker docker", source="a.md"),
        chunk_record("d2", "docker kubernetes", source="b.md"),
    ]
    index = BM25Index(docs, k1=1.5, b=0.75)

    scores = index.score_tokens(["docker"])

    n_docs = 2
    df = 2
    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    avgdl = (3 + 2) / 2
    d1 = idf * (3 * (1.5 + 1)) / (3 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    d2 = idf * (1 * (1.5 + 1)) / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / avgdl))

    assert scores[0] == pytest.approx(d1)
    assert scores[1] == pytest.approx(d2)
    assert scores[0] > scores[1]


def test_higher_term_frequency_ranks_first() -> None:
    retriever = BM25Retriever(
        [
            chunk_record("one", "docker runs a container", source="a.md"),
            chunk_record(
                "three",
                "docker docker docker runs a container",
                source="b.md",
            ),
        ]
    )

    result = retriever.retrieve("docker", top_k=2)

    assert [hit.chunk_id for hit in result.hits] == ["three", "one"]


def test_k1_and_b_are_configurable() -> None:
    docs = [
        chunk_record("d1", "docker docker docker", source="a.md"),
        chunk_record("d2", "docker kubernetes", source="b.md"),
    ]
    index = BM25Index(docs, k1=0.0, b=0.0)
    idf = math.log(1.0 + 0.5 / 2.5)

    scores = index.score_tokens(["docker"])

    assert scores[0] == pytest.approx(idf)
    assert scores[1] == pytest.approx(idf)


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (-0.1, 0.75),
        (float("nan"), 0.75),
        (float("inf"), 0.75),
        (1.5, -0.01),
        (1.5, 1.01),
        ("1.5", 0.75),
        (1.5, True),
    ],
)
def test_invalid_bm25_parameters_are_rejected(k1, b) -> None:
    with pytest.raises(ValueError):
        validate_bm25_params(k1, b)


def test_tokenizer_is_consistent_and_handles_punctuation() -> None:
    assert tokenize("AWS EC2 uses t3.micro!") == ["aws", "ec2", "uses", "t3", "micro"]
    assert tokenize("Docker, DOCKER and docker.") == ["docker", "docker", "and", "docker"]

    with pytest.raises(ValueError):
        tokenize(None)  # type: ignore[arg-type]


# -- validation and edge cases ---------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "???", None, 123, "a" * 1001])
def test_invalid_query_is_rejected(query) -> None:
    retriever = BM25Retriever(topic_records())

    with pytest.raises(ValueError):
        retriever.retrieve(query)  # type: ignore[arg-type]


def test_empty_collection_returns_an_empty_result() -> None:
    retriever = BM25Retriever([])

    result = retriever.retrieve("docker containers")

    assert not result.has_results
    assert result.candidates_seen == 0
    assert result.reason and "empty" in result.reason.lower()


def test_unmatched_terms_return_a_clear_reason() -> None:
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve("quantum black holes")

    assert not result.has_results
    assert result.candidates_seen == 0
    assert result.reason and "No chunk matched" in result.reason


def test_symbol_only_query_without_tokens_returns_a_reason() -> None:
    # This text passes the character check through letters, but the ASCII
    # tokenizer has no word to search for.
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve("ééé")

    assert not result.has_results
    assert result.reason and "no searchable words" in result.reason


def test_duplicate_documents_are_removed() -> None:
    first = chunk_record("same-id", "Docker runs containers.", source="a.md")
    duplicate_id = dict(first)
    duplicate_text = chunk_record(
        "other-id", "Docker runs containers.", source="a.md"
    )
    unique = chunk_record("unique", "Kubernetes runs pods.", source="b.md")

    retriever = BM25Retriever([first, duplicate_id, duplicate_text, unique])

    assert retriever.document_count == 2
    assert retriever.duplicates_removed == 2
    result = retriever.retrieve("docker containers", top_k=10)
    assert [hit.chunk_id for hit in result.hits] == ["same-id"]


def test_invalid_chunk_record_is_rejected() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        BM25Retriever([{"text": "docker", "source": "a.md"}])
    with pytest.raises(ValueError, match="mapping"):
        BM25Retriever(["not a record"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="list of chunk records"):
        BM25Retriever({"chunk_id": "x", "text": "docker", "source": "a.md"})  # type: ignore[arg-type]


# -- top k and output shape -------------------------------------------------


@pytest.mark.parametrize("top_k", [1, 2, 3, 5])
def test_top_k_is_configurable(top_k: int) -> None:
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve("docker kubernetes linux aws terraform", top_k=top_k)

    assert len(result.hits) <= top_k
    assert len(result.hits) == min(top_k, retriever.document_count)


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True, None])
def test_invalid_top_k_is_rejected(top_k) -> None:
    retriever = BM25Retriever(topic_records())

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("docker", top_k=top_k)  # type: ignore[arg-type]


def test_hits_preserve_ids_sources_and_metadata() -> None:
    retriever = BM25Retriever(topic_records())

    hit = retriever.retrieve("Amazon EC2 security group", top_k=1).hits[0]

    assert hit.chunk_id == "aws_ec2::0000"
    assert hit.source == "aws_services.md"
    assert hit.source_path == "data/cloud/aws_services.md"
    assert hit.heading_path == "Core AWS Services > Amazon EC2"
    assert hit.category == "cloud"
    assert hit.strategy == "keyword"
    assert hit.relevance_score == hit.score
    assert hit.metadata["source"] == "aws_services.md"
    assert hit.metadata["category"] == "cloud"
    assert "chunk_id" in hit.metadata
    payload = hit.as_dict()
    for key in ("chunk_id", "text", "source", "metadata", "score", "strategy"):
        assert key in payload


def test_min_score_filters_weak_matches() -> None:
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve("docker", min_score=1000.0)

    assert not result.has_results
    assert result.reason and "minimum BM25 score" in result.reason


def test_negative_min_score_is_rejected() -> None:
    retriever = BM25Retriever(topic_records())

    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("docker", min_score=-0.1)


def test_metadata_filter_is_applied_and_validated() -> None:
    retriever = BM25Retriever(topic_records())

    result = retriever.retrieve("docker server instance", filters={"category": "cloud"})

    assert result.hits
    assert all(hit.category == "cloud" for hit in result.hits)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve("docker", filters={"category": {"$ne": "cloud"}})
    with pytest.raises(InvalidFilterError):
        retriever.retrieve("docker", filters={"$where": "true"})


# -- JSONL loading, reuse and factory ---------------------------------------


def test_loads_the_existing_jsonl_chunks_file(tmp_path: Path) -> None:
    path = write_chunks(tmp_path / "chunks.jsonl", topic_records())

    retriever = BM25Retriever(chunks_path=path)

    assert retriever.document_count == 5
    assert retriever.chunks_sha256
    assert retriever.chunks_problems == []
    assert retriever.retrieve("Kubernetes Pods").hits[0].chunk_id == "kubernetes::0000"


def test_missing_or_empty_chunks_file_has_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ChunksFileError, match="not found"):
        BM25Retriever(chunks_path=tmp_path / "missing.jsonl")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ChunksFileError, match="empty"):
        BM25Retriever(chunks_path=empty)


def test_bm25_index_is_built_once_and_reused() -> None:
    retriever = BM25Retriever(topic_records())
    index_before = retriever.index

    first = retriever.retrieve("docker containers", top_k=3)
    second = retriever.search("docker containers", top_k=3)

    assert retriever.index is index_before
    assert [hit.chunk_id for hit in first.hits] == [hit.chunk_id for hit in second.hits]
    assert retriever.build_time_seconds >= 0.0


def test_factory_creates_keyword_retriever() -> None:
    retriever = create_retriever("keyword", chunks=topic_records())

    assert isinstance(retriever, BM25Retriever)
    assert isinstance(create_retriever("bm25", chunks=topic_records()), BM25Retriever)


def test_direct_index_search_returns_hits() -> None:
    index = BM25Index(topic_records())

    hits = index.search("terraform infrastructure", top_k=1)

    assert hits[0].chunk_id == "terraform::0000"
    assert hits[0].strategy == "keyword"
