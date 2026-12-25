"""Offline tests for deterministic local reranking."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.retrievers import LocalReranker, RetrievalHit, rerank_hits


def hit(
    chunk_id: str,
    text: str,
    score: float,
    *,
    source: str = "doc.md",
    metadata: dict | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        source=source,
        score=score,
        strategy="hybrid",
        metadata=metadata or {"chunk_id": chunk_id, "source": source},
        source_path=f"data/devops/{source}",
        heading_path="Heading > Section",
        category="devops",
    )


def test_rerank_puts_the_most_relevant_candidate_first() -> None:
    hits = [
        hit("low", "Kubernetes schedules pods on nodes.", 0.95),
        hit("high", "Docker images build Docker containers.", 0.40),
        hit("none", "Linux chmod changes file permissions.", 0.70),
    ]

    reranked = rerank_hits("docker containers images", hits)

    assert [item.chunk_id for item in reranked] == ["high", "low", "none"]
    assert reranked[0].score > 0.0
    assert reranked[1].score == 0.0
    assert reranked[2].score == 0.0


def test_rerank_preserves_original_score_rank_and_source() -> None:
    hits = [
        hit("a", "Kubernetes pods", 0.95, source="k8s.md"),
        hit("b", "Docker containers and images", 0.40, source="docker.md"),
    ]

    reranked = rerank_hits("docker image", hits)
    best = reranked[0]
    payload = best.as_dict()

    assert best.chunk_id == "b"
    assert best.original_score == pytest.approx(0.40)
    assert best.original_rank == 2
    assert best.strategy == "hybrid"
    assert best.source == "docker.md"
    assert best.metadata["chunk_id"] == "b"
    assert best.components["rerank_input_score"] == pytest.approx(0.40)
    assert best.components["rerank_input_rank"] == 2
    assert best.components["rerank_score"] == pytest.approx(best.score)
    assert best.components["rerank_terms_matched"] == 1
    assert payload["original_score"] == pytest.approx(0.40)
    assert payload["original_rank"] == 2
    assert payload["components"]["rerank_input_rank"] == 2

    other = reranked[1]
    assert other.original_score == pytest.approx(0.95)
    assert other.original_rank == 1


def test_rerank_score_follows_bm25_over_the_candidate_set() -> None:
    hits = [
        hit("a", "docker docker", 0.1),
        hit("b", "docker kubernetes", 0.9),
    ]
    idf = math.log(1.0 + (2 - 2 + 0.5) / (2 + 0.5))
    avgdl = 2.0
    k1, b = 1.5, 0.75
    denom_a = 2 + k1 * (1 - b + b * 2 / avgdl)
    denom_b = 1 + k1 * (1 - b + b * 2 / avgdl)
    expected_a = idf * (2 * (k1 + 1)) / denom_a
    expected_b = idf * (1 * (k1 + 1)) / denom_b

    reranked = rerank_hits("docker", hits)

    assert reranked[0].chunk_id == "a"
    assert reranked[0].score == pytest.approx(expected_a)
    assert reranked[1].score == pytest.approx(expected_b)
    assert expected_a > expected_b


def test_rerank_is_deterministic_and_stable_for_ties() -> None:
    hits = [
        hit("a", "docker container", 0.5),
        hit("b", "docker container", 0.4),
        hit("c", "docker container", 0.3),
    ]
    reranker = LocalReranker()

    first = reranker.rerank("docker", hits)
    second = reranker.rerank("docker", hits)

    assert [(h.chunk_id, h.score) for h in first] == [
        (h.chunk_id, h.score) for h in second
    ]
    assert [h.chunk_id for h in first] == ["a", "b", "c"]
    assert first[0].score == pytest.approx(first[1].score)
    assert first[1].score == pytest.approx(first[2].score)


def test_rerank_top_k_is_applied_and_validated() -> None:
    hits = [hit(f"c{i}", f"docker item {i}", 0.9 - i * 0.1) for i in range(4)]

    reranked = rerank_hits("docker", hits, top_k=2)

    assert len(reranked) == 2
    for value in (0, -1, 101, "2", 2.5, True):
        with pytest.raises(ValueError, match="top_k"):
            rerank_hits("docker", hits, top_k=value)  # type: ignore[arg-type]


def test_empty_hits_return_empty_list() -> None:
    assert rerank_hits("docker", []) == []
    assert LocalReranker().rerank("docker", []) == []


def test_invalid_query_and_hits_are_rejected() -> None:
    hits = [hit("a", "docker", 0.5)]
    for query in ("", "   ", "???", None, 123, "a" * 1001):
        with pytest.raises(ValueError):
            rerank_hits(query, hits)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="list of RetrievalHit"):
        rerank_hits("docker", "not a list")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="RetrievalHit"):
        rerank_hits("docker", [{"chunk_id": "a"}])  # type: ignore[list-item]


@pytest.mark.parametrize(("k1", "b"), [(-1.0, 0.75), (1.5, 1.5), ("1", 0.5), (True, 0.5)])
def test_invalid_bm25_parameters_are_rejected(k1, b) -> None:
    with pytest.raises(ValueError):
        LocalReranker(k1=k1, b=b)


def test_duplicate_chunk_ids_are_removed_keeping_best_rank() -> None:
    hits = [
        hit("a", "docker container", 0.9),
        hit("b", "docker kubernetes", 0.8),
        hit("a", "docker docker container", 0.1),
    ]

    reranked = rerank_hits("docker", hits)

    assert [item.chunk_id for item in reranked] == ["a", "b"]
    assert reranked[0].original_score == pytest.approx(0.9)


def test_second_rerank_keeps_first_original_information() -> None:
    hits = [hit("a", "docker container", 0.5), hit("b", "docker image", 0.7)]

    first = rerank_hits("docker container", hits)
    second = rerank_hits("docker image", first)
    item = next(hit for hit in second if hit.chunk_id == "a")

    assert item.original_score == pytest.approx(0.5)
    assert item.original_rank == 1
    assert item.components["rerank_input_score"] == pytest.approx(
        next(hit.score for hit in first if hit.chunk_id == "a")
    )
