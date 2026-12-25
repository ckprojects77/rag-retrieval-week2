"""Offline tests for configurable Top-K similarity retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.retrievers import (
    SemanticRetriever,
    SemanticRetrieverError,
    TopKRetriever,
    create_retriever,
)
from src.indexing import ChunkIndexer
from src.retrievers.base import RetrievalHit, dedupe_hits
from src.vector_store import clear_vector_store_cache
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import SAMPLE_CHUNKS, HashEmbeddings, write_chunks


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def make_topk(
    tmp_path: Path,
    *,
    min_score: float | None = 0.0,
    embeddings=None,
) -> tuple[TopKRetriever, Path]:
    index_dir, _, _ = build_temp_index(tmp_path, records=topic_records(), dim=64)
    retriever = TopKRetriever(
        embeddings if embeddings is not None else HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=min_score,
        vectorstore_dir=tmp_path / "vectorstore",
    )
    return retriever, index_dir


# -- sizes and ordering -----------------------------------------------------


@pytest.mark.parametrize(("top_k", "expected"), [(3, 3), (5, 5), (10, 5), (4, 4)])
def test_top_k_sizes(tmp_path: Path, top_k: int, expected: int) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve(
        "docker kubernetes aws linux terraform", top_k=top_k
    )

    assert result.strategy == "topk"
    assert len(result.hits) == expected
    assert all(hit.strategy == "topk" for hit in result.hits)


def test_fewer_results_than_k(tmp_path: Path) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve("docker container", top_k=10)

    assert len(result.hits) == 5
    assert result.top_k == 10


def test_similarity_ordering_and_scores(tmp_path: Path) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve("docker container image", top_k=5)

    assert result.hits[0].chunk_id == "docker::0000"
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(hit.relevance_score == hit.score for hit in result.hits)
    assert all(hit.distance is not None for hit in result.hits)
    assert all(0.0 <= hit.score <= 1.0 for hit in result.hits)


def test_default_zero_threshold_keeps_zero_similarity_chunks(tmp_path: Path) -> None:
    class OrthogonalEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 1.0, 0.0, 0.0]

    chunks_path = write_chunks(tmp_path / "ortho.jsonl", SAMPLE_CHUNKS)
    ChunkIndexer(
        embeddings=OrthogonalEmbeddings(),
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
    ).build()
    retriever = TopKRetriever(
        OrthogonalEmbeddings(),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    result = retriever.retrieve("docker container", top_k=3)

    assert len(result.hits) == 3
    assert all(hit.score == pytest.approx(0.0, abs=1e-6) for hit in result.hits)


def test_custom_top_k_matches_semantic_with_zero_threshold(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, records=topic_records(), dim=64)
    embeddings = HashEmbeddings(dim=64)
    topk = TopKRetriever(
        embeddings,
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )
    semantic = SemanticRetriever(
        embeddings,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    topk_result = topk.retrieve("kubernetes pod containers", top_k=3)
    semantic_result = semantic.retrieve("kubernetes pod containers", top_k=3)

    assert [h.chunk_id for h in topk_result.hits] == [
        h.chunk_id for h in semantic_result.hits
    ]
    assert topk_result.scores == semantic_result.scores
    assert all(hit.strategy == "topk" for hit in topk_result.hits)


# -- validation -------------------------------------------------------------


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True, None])
def test_invalid_top_k_is_rejected(tmp_path: Path, top_k) -> None:
    retriever, _ = make_topk(tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("docker container", top_k=top_k)  # type: ignore[arg-type]


@pytest.mark.parametrize("query", ["", "   ", "???", None, "a" * 1001])
def test_invalid_query_is_rejected(tmp_path: Path, query) -> None:
    retriever, _ = make_topk(tmp_path)

    with pytest.raises(ValueError):
        retriever.retrieve(query)  # type: ignore[arg-type]


def test_metadata_filter_is_applied(tmp_path: Path) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve(
        "docker server instance", top_k=5, filters={"category": "cloud"}
    )

    assert result.hits
    assert all(hit.category == "cloud" for hit in result.hits)


def test_custom_min_score_filters_results(tmp_path: Path) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve("docker container", top_k=5, min_score=0.99)

    assert not result.has_results
    assert result.reason and "close enough" in result.reason


# -- duplicate handling -----------------------------------------------------


def test_duplicate_database_results_are_removed(tmp_path: Path, monkeypatch) -> None:
    class DuplicateCollection:
        def count(self) -> int:
            return 3

        def get(self, **kwargs):
            return {"embeddings": [[0.0] * 4]}

        def query(self, **kwargs):
            # Distances are deliberately unsorted and id "a" appears twice.
            return {
                "ids": [["a", "b", "a"]],
                "documents": [["doc a", "doc b", "doc a better"]],
                "metadatas": [
                    [
                        {"chunk_id": "a", "source": "a.md"},
                        {"chunk_id": "b", "source": "b.md"},
                        {"chunk_id": "a", "source": "a.md"},
                    ]
                ],
                "distances": [[0.20, 0.30, 0.05]],
            }

    import src.retrievers.semantic as semantic_module

    monkeypatch.setattr(
        semantic_module, "get_collection", lambda *a, **k: DuplicateCollection()
    )
    retriever = TopKRetriever(
        HashEmbeddings(dim=4),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    result = retriever.retrieve("docker", top_k=5)

    assert [hit.chunk_id for hit in result.hits] == ["a", "b"]
    assert result.hits[0].score == pytest.approx(0.95)


def test_dedupe_hits_keeps_best_duplicate_score() -> None:
    hits = [
        RetrievalHit("a", "first", "a.md", 0.2, "topk"),
        RetrievalHit("b", "other", "b.md", 0.3, "topk"),
        RetrievalHit("a", "better", "a.md", 0.9, "topk"),
    ]

    unique = dedupe_hits(hits, limit=2)

    assert [hit.chunk_id for hit in unique] == ["a", "b"]
    assert unique[0].text == "better"
    assert unique[0].score == 0.9


# -- reuse of shared layers -------------------------------------------------


def test_embedding_is_cached_between_queries(tmp_path: Path) -> None:
    embeddings = HashEmbeddings(dim=64)
    retriever, _ = make_topk(tmp_path, embeddings=embeddings)

    retriever.retrieve("docker container", top_k=3)
    retriever.retrieve("docker container", top_k=5)
    retriever.retrieve("linux commands", top_k=1)

    assert embeddings.query_calls == ["docker container", "linux commands"]


def test_result_contains_standard_fields(tmp_path: Path) -> None:
    retriever, _ = make_topk(tmp_path)

    result = retriever.retrieve("terraform infrastructure", top_k=1)
    hit = result.hits[0]
    payload = hit.as_dict()

    assert hit.chunk_id == "terraform::0000"
    assert hit.source == "terraform.md"
    assert hit.metadata["source"] == "terraform.md"
    assert hit.strategy == "topk"
    for key in ("chunk_id", "text", "source", "metadata", "score", "strategy"):
        assert key in payload


def test_missing_index_raises(tmp_path: Path) -> None:
    retriever = TopKRetriever(
        HashEmbeddings(dim=64),
        index_dir=tmp_path / "no-index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(SemanticRetrieverError, match="No index found"):
        retriever.retrieve("docker", top_k=3)


def test_factory_creates_topk_retriever(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, records=topic_records())
    retriever = create_retriever(
        "topk",
        embeddings=HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    assert isinstance(retriever, TopKRetriever)
    assert len(retriever.retrieve("docker container", top_k=3).hits) == 3
