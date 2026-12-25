"""Offline tests for validated metadata retrieval."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from src.retrievers import (
    MetadataRetriever,
    MetadataRetrieverError,
    RetrievalHit,
    RetrieverResult,
    SUPPORTED_FILTER_FIELDS,
    create_retriever,
)
from src.vector_store import (
    InvalidFilterError,
    VectorStoreError,
    clear_vector_store_cache,
    get_collection,
)
from tests.retriever_helpers import (
    COLLECTION,
    add_titles,
    build_temp_index,
    topic_records,
)
from tests.stage2_fakes import SAMPLE_CHUNKS, HashEmbeddings, chunk_record


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def metadata_records() -> list[dict]:
    records = add_titles(topic_records())
    # Add one TXT record to test the real file_type metadata field.
    txt = chunk_record(
        "cloud_notes::0000",
        "Cloud notes describe regions and availability zones in simple words.",
        source="cloud_notes.txt",
        category="cloud",
        heading="Cloud Notes > Regions",
    )
    txt["file_type"] = "txt"
    txt["metadata"]["file_type"] = "txt"
    txt["title"] = "Cloud Notes"
    txt["metadata"]["title"] = "Cloud Notes"
    records.append(txt)
    return records


def make_metadata(
    tmp_path: Path,
    *,
    records=None,
    embeddings=None,
    semantic_retriever=None,
) -> MetadataRetriever:
    index_dir, _, _ = build_temp_index(
        tmp_path,
        records=records if records is not None else metadata_records(),
        dim=64,
    )
    return MetadataRetriever(
        embeddings,
        index_dir=index_dir,
        collection_name=COLLECTION,
        semantic_retriever=semantic_retriever,
        vectorstore_dir=tmp_path / "vectorstore",
    )


# -- filtering --------------------------------------------------------------


def test_category_filter(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.by_category("cloud", top_k=10)

    assert result.strategy == "metadata"
    assert result.has_results
    assert {hit.chunk_id for hit in result.hits} == {
        "aws_ec2::0000",
        "cloud_notes::0000",
    }
    assert all(hit.category == "cloud" for hit in result.hits)
    assert all(hit.score == 1.0 for hit in result.hits)


def test_source_filter(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.by_source("docker.md", top_k=10)

    assert [hit.chunk_id for hit in result.hits] == ["docker::0000"]
    assert result.hits[0].source == "docker.md"


def test_file_type_filter(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    txt = retriever.by_file_type("txt", top_k=10)
    md = retriever.by_file_type("markdown", top_k=10)

    assert [hit.chunk_id for hit in txt.hits] == ["cloud_notes::0000"]
    assert len(md.hits) == 5


def test_title_filter(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.by_title("Core AWS Services", top_k=10)

    assert [hit.chunk_id for hit in result.hits] == ["aws_ec2::0000"]


def test_multiple_filters_are_combined_with_and(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.retrieve(
        filters={"category": "cloud", "file_type": "txt"}, top_k=10
    )

    assert [hit.chunk_id for hit in result.hits] == ["cloud_notes::0000"]


def test_in_filter_is_supported(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.retrieve(
        filters={"source": {"$in": ["docker.md", "aws_services.md"]}},
        top_k=10,
    )

    assert {hit.chunk_id for hit in result.hits} == {"docker::0000", "aws_ec2::0000"}


def test_eq_filter_is_supported(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.retrieve(
        filters={"category": {"$eq": "devops"}}, top_k=10
    )

    assert len(result.hits) == 4
    assert all(hit.category == "devops" for hit in result.hits)


def test_top_k_limits_metadata_results(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.by_category("devops", top_k=2)

    assert len(result.hits) == 2
    assert result.candidates_seen >= 2


def test_original_metadata_is_preserved(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    hit = retriever.by_title("Core AWS Services").hits[0]
    payload = hit.as_dict()

    assert hit.chunk_id == "aws_ec2::0000"
    assert hit.source == "aws_services.md"
    assert hit.source_path == "data/cloud/aws_services.md"
    assert hit.heading_path == "Core AWS Services > Amazon EC2"
    assert hit.category == "cloud"
    assert hit.strategy == "metadata"
    assert hit.metadata["title"] == "Core AWS Services"
    assert hit.metadata["file_type"] == "markdown"
    for key in ("chunk_id", "text", "source", "metadata", "score", "strategy"):
        assert key in payload


def test_missing_metadata_field_returns_empty_result(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path, records=SAMPLE_CHUNKS)

    result = retriever.by_title("Core AWS Services")

    assert not result.has_results
    assert result.reason and "No chunks matched" in result.reason


def test_unknown_filter_value_returns_empty_result(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path)

    result = retriever.by_category("security")

    assert not result.has_results
    assert result.reason and "No chunks matched" in result.reason


def test_supported_fields_exclude_unsupported_technology(tmp_path: Path) -> None:
    assert "technology" not in SUPPORTED_FILTER_FIELDS
    for field in (
        "category",
        "source",
        "source_path",
        "file_type",
        "title",
        "heading_path",
        "strategy",
        "chunk_id",
    ):
        assert field in SUPPORTED_FILTER_FIELDS


# -- validation and security ------------------------------------------------


@pytest.mark.parametrize(
    "filters",
    [
        None,
        {},
    ],
)
def test_missing_or_empty_filter_is_rejected(tmp_path: Path, filters) -> None:
    retriever = make_metadata(tmp_path)

    with pytest.raises(ValueError, match="at least one metadata filter"):
        retriever.retrieve(filters=filters)


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True])
def test_invalid_top_k_is_rejected(tmp_path: Path, top_k) -> None:
    retriever = make_metadata(tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retriever.by_category("cloud", top_k=top_k)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "filters",
    [
        {"technology": "docker"},
        {"unknown_field": "cloud"},
        {"$where": "this.category == 'cloud'"},
        {"category; drop table": "cloud"},
        {"metadata.title": "Core AWS Services"},
        {"category": {"$ne": "cloud"}},
        {"category": {"$regex": ".*"}},
        {"category": {"$where": "true"}},
    ],
)
def test_invalid_filter_names_and_operators_are_rejected(tmp_path: Path, filters) -> None:
    retriever = make_metadata(tmp_path)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve(filters=filters)


@pytest.mark.parametrize(
    "filters",
    [
        {"category": ""},
        {"category": "   "},
        {"category": 5},
        {"category": ["cloud"]},
        {"category": {"$in": []}},
        {"category": {"$in": "cloud"}},
        {"category": {"$in": ["cloud", ""]}},
        {"category": {"$in": [f"v{i}" for i in range(101)]}},
        {"category": {"$eq": 5}},
        {"category": {"$eq": ""}},
        {"category": {"$eq": "cloud", "$in": ["cloud"]}},
    ],
)
def test_invalid_filter_values_are_rejected(tmp_path: Path, filters) -> None:
    retriever = make_metadata(tmp_path)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve(filters=filters)


def test_invalid_filter_is_rejected_before_database_access(
    tmp_path: Path, monkeypatch
) -> None:
    retriever = make_metadata(tmp_path)
    called = {"value": False}

    def should_not_open(*args, **kwargs):
        called["value"] = True
        raise AssertionError("database must not be opened for an invalid filter")

    import src.retrievers.metadata as metadata_module

    monkeypatch.setattr(metadata_module, "get_collection", should_not_open)

    with pytest.raises(InvalidFilterError):
        retriever.retrieve(filters={"$where": "true"})

    assert called["value"] is False


# -- database failures and empty collections --------------------------------


def test_empty_collection_returns_a_reason(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    get_collection(index_dir, COLLECTION, create=True)
    retriever = MetadataRetriever(
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    result = retriever.by_category("cloud")

    assert not result.has_results
    assert result.reason and "empty" in result.reason.lower()


def test_missing_index_raises_a_safe_error(tmp_path: Path) -> None:
    retriever = MetadataRetriever(
        index_dir=tmp_path / "missing",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(MetadataRetrieverError) as info:
        retriever.by_category("cloud")

    assert isinstance(info.value, VectorStoreError)
    assert "No index found" in str(info.value)
    assert not (tmp_path / "missing").exists()


def test_database_get_failure_is_safe_and_redacted(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    secret = "AIzaSyVerySecretKey1234567890"

    class BrokenCollection:
        def count(self) -> int:
            return 2

        def get(self, **kwargs):
            raise RuntimeError(f"database locked with {secret}")

    import src.retrievers.metadata as metadata_module

    monkeypatch.setattr(
        metadata_module, "get_collection", lambda *a, **k: BrokenCollection()
    )
    retriever = MetadataRetriever(
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(MetadataRetrieverError) as info:
        retriever.by_category("cloud")

    assert secret not in str(info.value)
    assert "metadata query failed" in str(info.value).lower()
    assert isinstance(info.value.__cause__, RuntimeError)
    assert all(secret not in record.getMessage() for record in caplog.records)


# -- combined metadata and semantic retrieval -------------------------------


def test_metadata_filter_combined_with_semantic_search(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path, embeddings=HashEmbeddings(dim=64))

    result = retriever.retrieve_semantic(
        "Amazon EC2 server instance",
        {"category": "cloud"},
        top_k=10,
        min_score=0.0,
    )

    assert result.strategy == "metadata+semantic"
    assert result.has_results
    assert all(hit.category == "cloud" for hit in result.hits)
    assert all(hit.strategy == "metadata+semantic" for hit in result.hits)
    assert result.scores == sorted(result.scores, reverse=True)
    assert all(0.0 <= hit.score <= 1.0 for hit in result.hits)


def test_combined_mode_requires_filter_and_query(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path, embeddings=HashEmbeddings(dim=64))

    with pytest.raises(ValueError, match="at least one filter"):
        retriever.retrieve("docker", semantic=True)
    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve("", filters={"category": "cloud"}, semantic=True)
    with pytest.raises(ValueError):
        retriever.retrieve(None, filters={"category": "cloud"}, semantic=True)


def test_combined_mode_uses_injected_semantic_retriever(tmp_path: Path) -> None:
    captured = {}

    class StubSemantic:
        def retrieve(self, query, top_k=4, filters=None, min_score=None):
            captured.update(
                query=query, top_k=top_k, filters=filters, min_score=min_score
            )
            return RetrieverResult(
                query=query,
                strategy="semantic",
                top_k=top_k,
                filters=filters,
                hits=[
                    RetrievalHit(
                        "cloud_notes::0000",
                        "cloud notes",
                        "cloud_notes.txt",
                        0.8,
                        "semantic",
                        {"chunk_id": "cloud_notes::0000", "category": "cloud"},
                    )
                ],
            )

    retriever = make_metadata(tmp_path, semantic_retriever=StubSemantic())

    result = retriever.retrieve_semantic(
        "cloud regions", {"category": "cloud"}, top_k=2, min_score=0.4
    )

    assert captured == {
        "query": "cloud regions",
        "top_k": 2,
        "filters": {"category": "cloud"},
        "min_score": 0.4,
    }
    assert result.strategy == "metadata+semantic"
    assert result.hits[0].strategy == "metadata+semantic"


def test_metadata_query_without_semantic_does_not_need_embeddings(tmp_path: Path) -> None:
    retriever = make_metadata(tmp_path, embeddings=None)

    result = retriever.retrieve("ignored question", filters={"category": "cloud"})

    assert result.has_results
    assert all(hit.category == "cloud" for hit in result.hits)
    assert result.query == "ignored question"


@pytest.mark.parametrize("query", [123, ["docker"]])
def test_non_text_metadata_query_is_rejected(tmp_path: Path, query) -> None:
    retriever = make_metadata(tmp_path)

    with pytest.raises(ValueError, match="query must be text"):
        retriever.retrieve(query, filters={"category": "cloud"})  # type: ignore[arg-type]


def test_factory_creates_metadata_retriever(tmp_path: Path) -> None:
    index_dir, _, _ = build_temp_index(tmp_path, records=metadata_records())
    retriever = create_retriever(
        "metadata",
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    assert isinstance(retriever, MetadataRetriever)
    assert retriever.by_category("cloud").has_results
