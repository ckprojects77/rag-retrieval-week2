"""Offline tests for semantic retrieval (fake embeddings, local ChromaDB)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.embeddings import (
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingService,
)
from src.retrievers import (
    SemanticRetriever,
    SemanticRetrieverError,
    create_retriever,
)
from src.vector_store import (
    IndexMetadataError,
    InvalidFilterError,
    VectorStoreError,
    build_index_metadata,
    clear_vector_store_cache,
    get_collection,
)
from tests.retriever_helpers import (
    COLLECTION,
    build_temp_index,
    write_custom_index_metadata,
)
from tests.stage2_fakes import HashEmbeddings, SAMPLE_CHUNKS


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def make_retriever(
    tmp_path: Path,
    *,
    dim: int = 64,
    min_score: float | None = 0.0,
    embeddings=None,
    collection_name: str = COLLECTION,
    write_metadata: bool = False,
) -> tuple[SemanticRetriever, HashEmbeddings]:
    index_dir, _, built = build_temp_index(
        tmp_path,
        dim=dim,
        collection_name=collection_name,
        write_metadata=write_metadata,
    )
    active = embeddings if embeddings is not None else HashEmbeddings(dim=dim)
    retriever = SemanticRetriever(
        active,
        index_dir=index_dir,
        collection_name=collection_name,
        min_score=min_score,
        vectorstore_dir=tmp_path / "vectorstore",
    )
    return retriever, built


# -- normal retrieval -------------------------------------------------------


def test_semantic_search_returns_ranked_relevant_chunks(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path)

    result = retriever.retrieve("docker container image", top_k=4)

    assert result.strategy == "semantic"
    assert result.has_results
    assert result.hits[0].chunk_id == "docker::0000"
    assert result.scores == sorted(result.scores, reverse=True)
    assert result.scores[0] > 0.0
    assert all(hit.strategy == "semantic" for hit in result.hits)
    assert all(0.0 <= hit.score <= 1.0 for hit in result.hits)


def test_query_embedding_is_generated_once_and_cached(tmp_path: Path) -> None:
    embeddings = HashEmbeddings(dim=64)
    retriever, _ = make_retriever(tmp_path, embeddings=embeddings)

    first = retriever.retrieve("docker container", top_k=2)
    second = retriever.retrieve("docker container", top_k=2)
    third = retriever.retrieve("kubernetes pod", top_k=2)

    assert embeddings.query_calls == ["docker container", "kubernetes pod"]
    assert [hit.chunk_id for hit in first.hits] == [hit.chunk_id for hit in second.hits]
    assert third.has_results


def test_metadata_is_preserved(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path)

    hit = retriever.retrieve("Amazon EC2 security group", top_k=1).hits[0]

    assert hit.chunk_id == "aws_ec2::0000"
    assert hit.source == "aws_services.md"
    assert hit.source_path == "data/cloud/aws_services.md"
    assert hit.heading_path == "Core AWS Services > Amazon EC2"
    assert hit.category == "cloud"
    assert hit.chunk_index == 0
    assert hit.metadata["source"] == "aws_services.md"
    assert hit.metadata["text_hash"]
    assert hit.distance is not None
    assert hit.relevance_score == hit.score


def test_page_number_and_citation_are_preserved(tmp_path: Path) -> None:
    from tests.stage2_fakes import chunk_record

    records = [
        chunk_record(
            "pdf::0001",
            "Amazon S3 stores objects in buckets. A bucket has a global name.",
            source="cloud_paper.pdf",
            category="cloud",
            heading="Cloud paper",
            page=2,
        )
    ]
    index_dir, _, _ = build_temp_index(tmp_path, records=records)
    retriever = SemanticRetriever(
        HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    hit = retriever.retrieve("S3 bucket objects", top_k=1).hits[0]

    assert hit.page == 2
    assert "page" not in hit.citation  # citation stays a short source label
    assert "cloud_paper.pdf" in hit.citation


def test_semantic_supports_metadata_filters(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path)

    result = retriever.retrieve(
        "docker server instance", top_k=4, filters={"category": "cloud"}
    )

    assert result.hits
    assert all(hit.category == "cloud" for hit in result.hits)


def test_search_alias_and_result_shape(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path)

    result = retriever.search("docker container", top_k=2)
    payload = result.as_dict()

    assert result.strategy == "semantic"
    assert result.chunks == result.hits == result.results
    assert result.citations
    for key in ("query", "strategy", "top_k", "hits", "reason"):
        assert key in payload
    for key in ("chunk_id", "text", "source", "metadata", "score", "strategy"):
        assert key in payload["hits"][0]


# -- dimension and failure handling ----------------------------------------


def test_query_and_index_dimension_mismatch_is_rejected(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path, dim=64, embeddings=HashEmbeddings(dim=32))

    with pytest.raises(EmbeddingDimensionError, match="stores 64"):
        retriever.retrieve("docker container")


def test_embedding_service_dimension_error_propagates(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, dim=64)
    service = EmbeddingService(
        HashEmbeddings(dim=32), expected_dimension=64, cache_size=4
    )
    retriever = SemanticRetriever(
        service,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(EmbeddingDimensionError, match="expects 64"):
        retriever.retrieve("docker container")


def test_embedding_failure_is_safe_and_hides_provider_secret(tmp_path: Path) -> None:
    class FailingQueryEmbeddings(HashEmbeddings):
        def embed_query(self, text: str, **kwargs):
            self.query_calls.append(text)
            raise PermissionError("bad key AIzaSyVerySecretKey1234567890")

    secret = "AIzaSyVerySecretKey1234567890"
    retriever, _ = make_retriever(
        tmp_path, embeddings=FailingQueryEmbeddings(dim=64)
    )

    with pytest.raises(EmbeddingError) as info:
        retriever.retrieve("docker container")

    assert secret not in str(info.value)
    assert "Check the Gemini API key" in str(info.value)


def test_temporary_embedding_error_is_retried_then_succeeds(tmp_path: Path) -> None:
    class FlakyEmbeddings(HashEmbeddings):
        def __init__(self) -> None:
            super().__init__(dim=64)
            self.failures = 1

        def embed_query(self, text: str, **kwargs):
            self.query_calls.append(text)
            if self.failures:
                self.failures -= 1
                raise TimeoutError("read timed out")
            return self._embed(text)

    index_dir, _, _ = build_temp_index(tmp_path, dim=64)
    waits: list[float] = []
    inner = FlakyEmbeddings()
    service = EmbeddingService(
        inner,
        expected_dimension=64,
        base_delay=0.0,
        max_delay=0.0,
        jitter=0.0,
        sleep=waits.append,
    )
    retriever = SemanticRetriever(
        service,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    result = retriever.retrieve("docker container")

    assert result.has_results
    assert result.hits[0].chunk_id == "docker::0000"
    assert inner.query_calls == ["docker container", "docker container"]
    assert waits == [0.0]


def test_missing_index_folder_raises_without_creating_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing-index"
    retriever = SemanticRetriever(
        HashEmbeddings(dim=64),
        index_dir=missing,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(SemanticRetrieverError) as info:
        retriever.retrieve("docker container")

    assert isinstance(info.value, VectorStoreError)
    assert "No index found" in str(info.value)
    assert not missing.exists()


def test_vector_database_query_failure_is_safe_and_redacted(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    secret = "AIzaSyVerySecretKey1234567890"

    class BrokenCollection:
        def count(self) -> int:
            return 2

        def get(self, **kwargs):
            return {"embeddings": [[0.0] * 4]}

        def query(self, **kwargs):
            raise RuntimeError(f"database locked with {secret}")

    import src.retrievers.semantic as semantic_module

    monkeypatch.setattr(
        semantic_module, "get_collection", lambda *a, **k: BrokenCollection()
    )
    retriever = SemanticRetriever(
        HashEmbeddings(dim=4),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(SemanticRetrieverError) as info:
        retriever.retrieve("docker container")

    assert secret not in str(info.value)
    assert "vector search failed" in str(info.value).lower()
    assert isinstance(info.value.__cause__, RuntimeError)
    assert all(secret not in record.getMessage() for record in caplog.records)


def test_empty_collection_returns_a_reason_without_embedding(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    get_collection(index_dir, COLLECTION, create=True)
    embeddings = HashEmbeddings(dim=64)
    retriever = SemanticRetriever(
        embeddings,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    result = retriever.retrieve("docker container")

    assert not result.has_results
    assert result.reason and "empty" in result.reason.lower()
    assert embeddings.query_calls == []


def test_threshold_returns_empty_result_with_reason(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path, min_score=0.0)

    result = retriever.retrieve("quantum black holes", min_score=0.99)

    assert not result.has_results
    assert result.best_score is not None
    assert result.reason and "close enough" in result.reason


def test_unknown_filter_value_returns_empty_result(tmp_path: Path) -> None:
    retriever, _ = make_retriever(tmp_path)

    result = retriever.retrieve(
        "docker container", filters={"category": "security"}, min_score=0.0
    )

    assert not result.has_results
    assert result.reason and "metadata filter" in result.reason


# -- input validation -------------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "???", None, 12, "a" * 1001])
def test_invalid_query_is_rejected(tmp_path: Path, query) -> None:
    retriever, _ = make_retriever(tmp_path)

    with pytest.raises(ValueError):
        retriever.retrieve(query)  # type: ignore[arg-type]


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True])
def test_invalid_top_k_is_rejected(tmp_path: Path, top_k) -> None:
    retriever, _ = make_retriever(tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("docker", top_k=top_k)  # type: ignore[arg-type]


@pytest.mark.parametrize("score", [1.1, -1.1, float("nan"), "0.5", True])
def test_invalid_min_score_is_rejected(tmp_path: Path, score) -> None:
    retriever, _ = make_retriever(tmp_path)

    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("docker", min_score=score)


@pytest.mark.parametrize(
    "filters",
    [
        {"unknown_field": "x"},
        {"technology": "docker"},
        {"category": {"$ne": "cloud"}},
        {"$where": "this.category == 'cloud'"},
        {"category": ""},
        {"category": {"$in": []}},
    ],
)
def test_invalid_filters_are_rejected(tmp_path: Path, filters) -> None:
    retriever, _ = make_retriever(tmp_path)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve("docker", filters=filters)


# -- index metadata validation ---------------------------------------------


def test_metadata_dimension_mismatch_is_rejected(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, dim=64)
    store_dir = tmp_path / "vectorstore"
    build_index_metadata(
        index_dir=index_dir,
        collection_name=COLLECTION,
        embedding_model="models/gemini-embedding-001",
        embedding_dimension=3072,
        chunks_file=tmp_path / "chunks.jsonl",
        chunks_sha256="test-sha",
        chunks_count=4,
        vectorstore_dir=store_dir,
    )
    service = EmbeddingService(
        HashEmbeddings(dim=64),
        model="models/gemini-embedding-001",
        expected_dimension=64,
    )
    retriever = SemanticRetriever(
        service,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=store_dir,
    )

    with pytest.raises(IndexMetadataError, match="embedding dimension"):
        retriever.retrieve("docker container")


def test_metadata_model_mismatch_is_rejected(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, dim=64)
    store_dir = write_custom_index_metadata(
        tmp_path,
        index_dir,
        embedding_model="models/other-embedding",
        embedding_dimension=64,
    )
    service = EmbeddingService(
        HashEmbeddings(dim=64),
        model="models/gemini-embedding-001",
        expected_dimension=64,
    )
    retriever = SemanticRetriever(
        service,
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=store_dir,
    )

    with pytest.raises(IndexMetadataError, match="embedding model"):
        retriever.retrieve("docker container")


def test_corrupt_metadata_file_is_reported(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, dim=64)
    store_dir = tmp_path / "vectorstore"
    store_dir.mkdir()
    (store_dir / "index_metadata.json").write_text("{not json", encoding="utf-8")
    retriever = SemanticRetriever(
        HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=store_dir,
    )

    with pytest.raises(IndexMetadataError, match="not valid JSON"):
        retriever.retrieve("docker container")


def test_factory_creates_semantic_retriever(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path)
    retriever = create_retriever(
        "semantic",
        embeddings=HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    assert isinstance(retriever, SemanticRetriever)
    assert retriever.retrieve("docker container").has_results
