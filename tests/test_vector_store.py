"""Offline tests for the Stage 2 vector store layer and index metadata."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexing import ChunkIndexer
from src.vector_store import (
    IndexMetadataError,
    InvalidCollectionNameError,
    InvalidFilterError,
    VectorStoreError,
    build_index_metadata,
    check_metadata_matches,
    clear_vector_store_cache,
    get_client,
    get_collection,
    metadata_path,
    read_index_metadata,
    resolve_index_dir,
    validate_collection_name,
    validate_filter,
    validate_index_metadata,
    write_index_metadata,
)
from tests.stage2_fakes import SAMPLE_CHUNKS, HashEmbeddings, write_chunks


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


# -- collection names -------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["cloud_devops", "test-collection-1", "abc", "A" * 63],
)
def test_valid_collection_names_are_accepted(name: str) -> None:
    assert validate_collection_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "  ",
        "ab",
        "a" * 64,
        "has space",
        "has.dot",
        "../escape",
        "_leading",
        "trailing-",
        "bad/slash",
        None,
        123,
    ],
)
def test_invalid_collection_names_are_rejected(name) -> None:
    with pytest.raises(InvalidCollectionNameError):
        validate_collection_name(name)


# -- metadata filters -------------------------------------------------------


def test_allowed_filters_are_cleaned() -> None:
    assert validate_filter(None) is None
    assert validate_filter({}) is None
    assert validate_filter({"category": " cloud "}) == {"category": "cloud"}
    assert validate_filter({"category": {"$in": ["cloud", "devops"]}}) == {
        "category": {"$in": ["cloud", "devops"]}
    }
    assert validate_filter({"source": {"$eq": "docker.md"}}) == {
        "source": {"$eq": "docker.md"}
    }


@pytest.mark.parametrize(
    "where",
    [
        "category=cloud",
        {"unknown_field": "cloud"},
        {"category": ""},
        {"category": 5},
        {"category": {"$ne": "cloud"}},
        {"category": {"$in": []}},
        {"category": {"$in": "cloud"}},
        {"category": {"$in": ["ok", ""]}},
        {"category": {"$in": [str(i) for i in range(101)]}},
        {"$where": "this.category == 'cloud'"},
        {"category; drop table": "cloud"},
        {"category": {"$eq": "cloud", "$in": ["cloud"]}},
    ],
)
def test_disallowed_filters_are_rejected(where) -> None:
    with pytest.raises(InvalidFilterError):
        validate_filter(where)


# -- cached collection access ----------------------------------------------


def test_collection_is_created_and_reused_from_cache(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"

    first = get_collection(index_dir, "cache_test", create=True)
    second = get_collection(index_dir, "cache_test", create=True)
    client_one = get_client(index_dir)
    client_two = get_client(index_dir)

    assert first is second
    assert client_one is client_two
    assert index_dir.exists()

    clear_vector_store_cache()
    third = get_collection(index_dir, "cache_test", create=False)
    assert third is not first
    assert third.count() == 0


def test_missing_index_folder_raises_without_creating_it(tmp_path: Path) -> None:
    index_dir = tmp_path / "missing"

    with pytest.raises(VectorStoreError, match="python indexing.py"):
        get_collection(index_dir, "missing_test", create=False)

    assert not index_dir.exists()


def test_missing_collection_raises_with_clear_message(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    get_client(index_dir)  # create the folder only

    with pytest.raises(VectorStoreError, match="was not found"):
        get_collection(index_dir, "absent_collection", create=False)


def test_invalid_collection_name_is_rejected_before_database_access(tmp_path: Path) -> None:
    with pytest.raises(InvalidCollectionNameError):
        get_collection(tmp_path / "index", "../bad", create=True)


def test_resolve_index_dir_honours_roots(tmp_path: Path) -> None:
    root = tmp_path / "root"
    inside = resolve_index_dir(root / "index", roots=[root])
    assert inside == (root / "index").resolve()

    from src.security import PathTraversalError

    with pytest.raises(PathTraversalError):
        resolve_index_dir(tmp_path / "other" / "index", roots=[root])


# -- index metadata file ----------------------------------------------------


def valid_metadata(**overrides) -> dict:
    record = {
        "collection": "cloud_devops",
        "index_dir": "index",
        "embedding_model": "models/gemini-embedding-001",
        "embedding_dimension": 3072,
        "chunks_count": 10,
        "stored_chunks": 10,
        "schema_version": 1,
    }
    record.update(overrides)
    return record


def test_metadata_writes_and_reads_atomically(tmp_path: Path) -> None:
    store_dir = tmp_path / "vectorstore"

    written = write_index_metadata(valid_metadata(), store_dir)
    loaded = read_index_metadata(store_dir)

    assert written == metadata_path(store_dir)
    assert written.exists()
    assert loaded is not None
    assert loaded["collection"] == "cloud_devops"
    assert loaded["embedding_dimension"] == 3072
    assert loaded["updated_at"]
    assert list(store_dir.glob("*.tmp")) == []


def test_missing_metadata_returns_none(tmp_path: Path) -> None:
    assert read_index_metadata(tmp_path / "vectorstore") is None


def test_corrupt_metadata_raises_a_clear_error(tmp_path: Path) -> None:
    store_dir = tmp_path / "vectorstore"
    store_dir.mkdir()
    metadata_path(store_dir).write_text("{not json", encoding="utf-8")

    with pytest.raises(IndexMetadataError, match="not valid JSON"):
        read_index_metadata(store_dir)


def test_metadata_that_is_not_an_object_is_rejected(tmp_path: Path) -> None:
    store_dir = tmp_path / "vectorstore"
    store_dir.mkdir()
    metadata_path(store_dir).write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(IndexMetadataError, match="JSON object"):
        read_index_metadata(store_dir)


def test_metadata_that_cannot_be_json_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(IndexMetadataError, match="cannot be written as JSON"):
        write_index_metadata({"bad": object()}, tmp_path / "vectorstore")


@pytest.mark.parametrize(
    "overrides",
    [
        {"collection": ""},
        {"collection": "../bad"},
        {"embedding_model": ""},
        {"index_dir": ""},
        {"embedding_dimension": 0},
        {"embedding_dimension": "3072"},
        {"stored_chunks": -1},
        {"chunks_count": True},
    ],
)
def test_invalid_metadata_is_rejected(overrides: dict) -> None:
    with pytest.raises(IndexMetadataError):
        validate_index_metadata(valid_metadata(**overrides))


def test_build_index_metadata_records_the_real_collection_count(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    index_dir = tmp_path / "index"
    collection_name = "meta_test"
    ChunkIndexer(
        embeddings=HashEmbeddings(),
        chunks_path=chunks_path,
        index_dir=index_dir,
        collection_name=collection_name,
    ).build()
    store_dir = tmp_path / "vectorstore"

    record = build_index_metadata(
        index_dir=index_dir,
        collection_name=collection_name,
        embedding_model="models/gemini-embedding-001",
        chunks_file=chunks_path,
        chunks_sha256="abc123",
        chunks_count=4,
        vectorstore_dir=store_dir,
    )

    assert record["stored_chunks"] == 4
    assert record["chunks_count"] == 4
    assert record["embedding_dimension"] == 3072
    loaded = read_index_metadata(store_dir)
    assert loaded is not None
    assert loaded["collection"] == collection_name
    assert loaded["chunks_sha256"] == "abc123"


def test_build_index_metadata_without_index_records_zero(tmp_path: Path) -> None:
    record = build_index_metadata(
        index_dir=tmp_path / "no-index",
        collection_name="no_index_test",
        embedding_model="models/gemini-embedding-001",
        vectorstore_dir=tmp_path / "vectorstore",
    )

    assert record["stored_chunks"] == 0
    assert not (tmp_path / "no-index").exists()


def test_check_metadata_matches_reports_model_dimension_and_collection() -> None:
    record = valid_metadata()

    check_metadata_matches(
        record,
        embedding_model="models/gemini-embedding-001",
        embedding_dimension=3072,
        collection_name="cloud_devops",
    )

    with pytest.raises(IndexMetadataError, match="embedding model"):
        check_metadata_matches(record, embedding_model="models/other")
    with pytest.raises(IndexMetadataError, match="embedding dimension"):
        check_metadata_matches(record, embedding_dimension=768)
    with pytest.raises(IndexMetadataError, match="collection"):
        check_metadata_matches(record, collection_name="other_collection")
