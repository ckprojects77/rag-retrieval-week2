"""Offline tests for safe ChromaDB index rebuilds and metadata updates."""

from __future__ import annotations

import time

import pytest

from src.common import QuotaExhaustedError
from src.indexing import ChunkIndexer, EmbeddingMismatchError, index_status
from src.vector_store import (
    clear_vector_store_cache,
    read_index_metadata,
)
from tests.stage2_fakes import (
    SAMPLE_CHUNKS,
    FailingEmbeddings,
    HashEmbeddings,
    chunk_record,
    write_chunks,
)


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def make_indexer(
    tmp_path,
    records,
    embeddings=None,
    *,
    collection: str = "safe_rebuild_test",
    vectorstore: bool = True,
) -> tuple[ChunkIndexer, object]:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", records)
    indexer = ChunkIndexer(
        embeddings=embeddings or HashEmbeddings(dim=32),
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name=collection,
        vectorstore_dir=(tmp_path / "vectorstore") if vectorstore else None,
    )
    return indexer, chunks_path


def test_rebuild_builds_new_collection_and_records_metadata(tmp_path) -> None:
    indexer, chunks_path = make_indexer(tmp_path, SAMPLE_CHUNKS)
    first = indexer.build()
    assert first.error is None
    assert first.indexed_total == 4

    extra = chunk_record(
        "docker::0001",
        "A Docker volume keeps data after a container stops.",
        source="docker.md",
        category="devops",
        heading="Docker Basics > Volumes",
    )
    write_chunks(chunks_path, [*SAMPLE_CHUNKS, extra])
    rebuilt = indexer.build(rebuild=True)

    assert rebuilt.error is None
    assert rebuilt.added == 5
    assert rebuilt.updated == 0
    assert rebuilt.indexed_total == 5
    assert rebuilt.embedding_dimension == 32
    clear_vector_store_cache()
    status = index_status(tmp_path / "index", "safe_rebuild_test")
    assert status["count"] == 5
    assert status["manifest"]["stored_chunks"] == 5
    assert status["manifest"]["embedding_dimension"] == 32
    metadata = read_index_metadata(tmp_path / "vectorstore")
    assert metadata is not None
    assert metadata["stored_chunks"] == 5
    assert metadata["chunks_count"] == 5
    assert metadata["embedding_dimension"] == 32


def test_failed_rebuild_keeps_old_index_manifest_and_metadata(tmp_path) -> None:
    indexer, chunks_path = make_indexer(tmp_path, SAMPLE_CHUNKS)
    indexer.build()
    before = read_index_metadata(tmp_path / "vectorstore")

    extra = chunk_record(
        "docker::0001",
        "A Docker volume keeps data after a container stops.",
        source="docker.md",
        category="devops",
        heading="Docker Basics > Volumes",
    )
    write_chunks(chunks_path, [*SAMPLE_CHUNKS, extra])
    failing = ChunkIndexer(
        embeddings=FailingEmbeddings(
            error=QuotaExhaustedError("Gemini says the embedding quota is used up.")
        ),
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name="safe_rebuild_test",
        vectorstore_dir=tmp_path / "vectorstore",
    )

    stats = failing.build(rebuild=True)

    assert stats.error is not None
    assert "quota" in stats.error.lower()
    assert stats.hint and "not changed" in stats.hint.lower()
    assert stats.indexed_total == 4
    clear_vector_store_cache()
    status = index_status(tmp_path / "index", "safe_rebuild_test")
    assert status["count"] == 4
    assert status["manifest"]["stored_chunks"] == 4
    after = read_index_metadata(tmp_path / "vectorstore")
    assert after == before


def test_partial_embedding_result_does_not_replace_old_index(tmp_path) -> None:
    indexer, chunks_path = make_indexer(tmp_path, SAMPLE_CHUNKS)
    indexer.build()

    extra = chunk_record(
        "docker::0001",
        "A Docker volume keeps data after a container stops.",
        source="docker.md",
        category="devops",
        heading="Docker Basics > Volumes",
    )
    write_chunks(chunks_path, [*SAMPLE_CHUNKS, extra])
    failing = ChunkIndexer(
        embeddings=FailingEmbeddings(short_result=True),
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name="safe_rebuild_test",
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(EmbeddingMismatchError):
        failing.build(rebuild=True)

    clear_vector_store_cache()
    assert index_status(tmp_path / "index", "safe_rebuild_test")["count"] == 4


def test_no_temporary_collections_remain_after_rebuild(tmp_path) -> None:
    import chromadb

    indexer, _ = make_indexer(tmp_path, SAMPLE_CHUNKS)
    indexer.build()
    indexer.build(rebuild=True)

    client = chromadb.PersistentClient(
        path=str(tmp_path / "index"),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    names = sorted(collection.name for collection in client.list_collections())
    assert names == ["safe_rebuild_test"]


def test_failed_rebuild_creates_no_staging_collection(tmp_path) -> None:
    import chromadb

    indexer, chunks_path = make_indexer(tmp_path, SAMPLE_CHUNKS)
    indexer.build()
    extra = chunk_record(
        "docker::0001",
        "A Docker volume keeps data after a container stops.",
        source="docker.md",
        category="devops",
        heading="Docker Basics > Volumes",
    )
    write_chunks(chunks_path, [*SAMPLE_CHUNKS, extra])
    failing = ChunkIndexer(
        embeddings=FailingEmbeddings(
            error=QuotaExhaustedError("Gemini says the embedding quota is used up.")
        ),
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name="safe_rebuild_test",
        vectorstore_dir=tmp_path / "vectorstore",
    )
    failing.build(rebuild=True)

    client = chromadb.PersistentClient(
        path=str(tmp_path / "index"),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    names = sorted(collection.name for collection in client.list_collections())
    assert names == ["safe_rebuild_test"]
