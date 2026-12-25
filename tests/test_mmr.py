"""Offline tests for Maximal Marginal Relevance (MMR) retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.embeddings import EmbeddingError
from src.indexing import ChunkIndexer
from src.retrievers import (
    MMRRetriever,
    MMRRetrieverError,
    RetrievalHit,
    RetrieverResult,
    SemanticRetriever,
    SemanticRetrieverError,
    create_retriever,
)
from src.vector_store import (
    InvalidFilterError,
    clear_vector_store_cache,
    get_collection,
)
from tests.retriever_helpers import COLLECTION
from tests.stage2_fakes import HashEmbeddings, chunk_record, write_chunks

SECRET = "AIzaSyVerySecretKey1234567890"

TEXTS = {
    "d1": "Docker containers run Docker images from Dockerfiles.",
    "d2": "Docker containers start from Docker images and Dockerfiles quickly.",
    "k8s": "Kubernetes Pods schedule containers on Kubernetes nodes with kubectl.",
    "linux": "Linux chmod changes file permissions in a shell.",
    "aws": "Amazon AWS EC2 gives virtual servers and security groups.",
}

VECTORS = {
    "d1": [0.8, 0.6, 0.0],
    "d2": [0.78, 0.6258, 0.0],
    "k8s": [0.6, -0.8, 0.0],
    "linux": [0.0, 0.0, 1.0],
    "aws": [0.4, 0.4, 0.8246],
}


class FixedEmbeddings:
    """Deterministic vectors chosen to test relevance and redundancy."""

    def __init__(self, query_vector=(1.0, 0.0, 0.0), *, fail_query=None):
        self.query_vector = list(query_vector)
        self.fail_query = fail_query
        self.query_calls: list[str] = []

    def embed_documents(self, texts):
        return [list(VECTORS[_id_for_text(text)]) for text in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        if self.fail_query is not None:
            raise self.fail_query
        return list(self.query_vector)


def _id_for_text(text: str) -> str:
    for key, value in TEXTS.items():
        if value == text:
            return key
    raise AssertionError(f"unexpected text: {text!r}")


def mmr_records() -> list[dict]:
    return [
        chunk_record(
            "d1",
            TEXTS["d1"],
            source="docker.md",
            category="devops",
            heading="Docker Basics > Containers",
        ),
        chunk_record(
            "d2",
            TEXTS["d2"],
            source="docker.md",
            category="devops",
            heading="Docker Basics > Images",
        ),
        chunk_record(
            "k8s",
            TEXTS["k8s"],
            source="kubernetes.md",
            category="devops",
            heading="Kubernetes Basics > Pods",
        ),
        chunk_record(
            "linux",
            TEXTS["linux"],
            source="linux_commands.md",
            category="devops",
            heading="Linux Basics > Permissions",
        ),
        chunk_record(
            "aws",
            TEXTS["aws"],
            source="aws_services.md",
            category="cloud",
            heading="Core AWS Services > EC2",
        ),
    ]


@pytest.fixture(scope="module")
def mmr_index(tmp_path_factory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("mmr")
    chunks_path = write_chunks(tmp / "chunks.jsonl", mmr_records())
    ChunkIndexer(
        embeddings=FixedEmbeddings(),
        chunks_path=chunks_path,
        index_dir=tmp / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
    ).build()
    return tmp, tmp / "index"


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def make_mmr(tmp: Path, index_dir: Path | None = None, *, embeddings=None, **kwargs):
    active = embeddings if embeddings is not None else FixedEmbeddings()
    kwargs.setdefault("min_score", 0.0)
    return MMRRetriever(
        active,
        index_dir=index_dir or tmp / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        **kwargs,
    )


# -- relevance and diversity ------------------------------------------------


def test_mmr_balances_relevance_and_diversity(mmr_index) -> None:
    tmp, _ = mmr_index
    semantic = SemanticRetriever(
        FixedEmbeddings(),
        index_dir=tmp / "index",
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp / "vectorstore",
    )
    semantic_result = semantic.retrieve("docker containers", top_k=2)
    assert [hit.chunk_id for hit in semantic_result.hits] == ["d1", "d2"]

    result = make_mmr(tmp).retrieve("docker containers", top_k=2)

    assert result.strategy == "mmr"
    assert [hit.chunk_id for hit in result.hits] == ["d1", "k8s"]
    assert result.hits[0].score == pytest.approx(0.7 * 0.8)
    assert result.hits[1].score == pytest.approx(0.7 * 0.6)
    assert result.hits[1].components["max_similarity_to_selected"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert result.hits[0].components["max_similarity_to_selected"] == 0.0
    assert result.hits[1].components["semantic_score"] == pytest.approx(0.6)
    assert result.hits[1].components["semantic_rank"] == 3
    assert result.hits[1].original_score == pytest.approx(0.6)
    assert result.hits[1].original_rank == 3
    assert result.candidates_seen == 5


def test_lambda_one_matches_semantic_ranking(mmr_index) -> None:
    tmp, _ = mmr_index
    semantic = SemanticRetriever(
        FixedEmbeddings(),
        index_dir=tmp / "index",
        collection_name=COLLECTION,
        min_score=0.0,
        vectorstore_dir=tmp / "vectorstore",
    )
    semantic_hits = semantic.retrieve("docker containers", top_k=3).hits

    result = make_mmr(tmp, lambda_param=1.0).retrieve("docker containers", top_k=3)

    assert [hit.chunk_id for hit in result.hits] == [
        hit.chunk_id for hit in semantic_hits
    ]
    assert result.scores == pytest.approx([hit.score for hit in semantic_hits])
    assert [hit.original_rank for hit in result.hits] == [1, 2, 3]


def test_lambda_zero_prefers_diverse_candidates(mmr_index) -> None:
    tmp, _ = mmr_index

    result = make_mmr(tmp, lambda_param=0.0).retrieve("docker containers", top_k=2)

    assert [hit.chunk_id for hit in result.hits] == ["d1", "k8s"]
    assert all(hit.score == 0.0 for hit in result.hits)
    assert result.hits[1].components["max_similarity_to_selected"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_per_call_lambda_overrides_the_default(mmr_index) -> None:
    tmp, _ = mmr_index
    retriever = make_mmr(tmp, lambda_param=1.0)

    pure_relevance = retriever.retrieve("docker containers", top_k=2)
    diverse = retriever.retrieve("docker containers", top_k=2, lambda_param=0.0)

    assert [hit.chunk_id for hit in pure_relevance.hits] == ["d1", "d2"]
    assert [hit.chunk_id for hit in diverse.hits] == ["d1", "k8s"]


def test_top_k_is_configurable(mmr_index) -> None:
    tmp, _ = mmr_index
    retriever = make_mmr(tmp)

    for top_k in (1, 2, 3, 5, 10):
        result = retriever.retrieve("docker containers", top_k=top_k)
        assert len(result.hits) == min(top_k, 5)
        assert all(hit.strategy == "mmr" for hit in result.hits)


# -- validation -------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [-0.01, 1.01, float("nan"), float("inf"), "0.5", True, None],
)
def test_invalid_lambda_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="lambda_param"):
        MMRRetriever(embeddings=None, lambda_param=value)


@pytest.mark.parametrize(
    "value",
    [-0.01, 1.01, float("nan"), float("inf"), "0.5", True],
)
def test_invalid_lambda_override_is_rejected(mmr_index, value) -> None:
    tmp, _ = mmr_index
    retriever = make_mmr(tmp)

    with pytest.raises(ValueError, match="lambda_param"):
        retriever.retrieve("docker containers", lambda_param=value)


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True, None])
def test_invalid_top_k_is_rejected(mmr_index, top_k) -> None:
    tmp, _ = mmr_index

    with pytest.raises(ValueError, match="top_k"):
        make_mmr(tmp).retrieve("docker containers", top_k=top_k)


@pytest.mark.parametrize("candidate_k", [0, -1, 101, "5", 2.5, True])
def test_invalid_candidate_k_is_rejected(mmr_index, candidate_k) -> None:
    tmp, _ = mmr_index

    with pytest.raises(ValueError, match="candidate_k"):
        make_mmr(tmp, candidate_k=candidate_k)


def test_candidate_k_smaller_than_top_k_is_rejected(mmr_index) -> None:
    tmp, _ = mmr_index
    retriever = make_mmr(tmp, candidate_k=2)

    with pytest.raises(ValueError, match="candidate_k"):
        retriever.retrieve("docker containers", top_k=3)
    with pytest.raises(ValueError, match="candidate_k"):
        make_mmr(tmp).retrieve("docker containers", top_k=4, candidate_k=3)


def test_candidate_k_is_configurable_and_recorded(mmr_index) -> None:
    tmp, _ = mmr_index

    default = make_mmr(tmp).retrieve("docker containers", top_k=2)
    explicit = make_mmr(tmp, candidate_k=3).retrieve("docker containers", top_k=2)
    override = make_mmr(tmp).retrieve(
        "docker containers", top_k=2, candidate_k=4
    )

    assert default.details["candidate_k"] == 20
    assert explicit.details["candidate_k"] == 3
    assert override.details["candidate_k"] == 4
    assert explicit.candidates_seen == 3


@pytest.mark.parametrize("query", ["", "   ", "???", None, 12, "a" * 1001])
def test_invalid_query_is_rejected(mmr_index, query) -> None:
    tmp, _ = mmr_index

    with pytest.raises(ValueError):
        make_mmr(tmp).retrieve(query)


@pytest.mark.parametrize("min_score", [1.5, -1.5, float("nan"), "0.5", True])
def test_invalid_min_score_is_rejected(mmr_index, min_score) -> None:
    tmp, _ = mmr_index

    with pytest.raises(ValueError, match="min_score"):
        make_mmr(tmp, min_score=min_score)
    with pytest.raises(ValueError, match="min_score"):
        make_mmr(tmp).retrieve("docker containers", min_score=min_score)
    with pytest.raises(ValueError, match="min_score"):
        make_mmr(tmp, min_score=None)


def test_invalid_filter_is_rejected_before_database_access(
    mmr_index, monkeypatch
) -> None:
    tmp, _ = mmr_index
    import src.retrievers.mmr as mmr_module
    import src.retrievers.semantic as semantic_module

    def should_not_open(*args, **kwargs):
        raise AssertionError("database must not be opened for invalid input")

    monkeypatch.setattr(mmr_module, "get_collection", should_not_open)
    monkeypatch.setattr(semantic_module, "get_collection", should_not_open)
    retriever = make_mmr(tmp)

    for filters in (
        {"unknown_field": "x"},
        {"$where": "true"},
        {"category": {"$ne": "cloud"}},
    ):
        with pytest.raises(InvalidFilterError):
            retriever.retrieve("docker containers", filters=filters)
    with pytest.raises(ValueError):
        retriever.retrieve("docker containers", lambda_param=2.0)
    with pytest.raises(ValueError):
        retriever.retrieve("docker containers", top_k=0)


# -- metadata, filters and empty results ------------------------------------


def test_metadata_and_source_are_preserved(mmr_index) -> None:
    tmp, _ = mmr_index

    hit = make_mmr(tmp).retrieve("docker containers", top_k=1).hits[0]
    payload = hit.as_dict()

    assert hit.chunk_id == "d1"
    assert hit.source == "docker.md"
    assert hit.source_path == "data/devops/docker.md"
    assert hit.heading_path == "Docker Basics > Containers"
    assert hit.category == "devops"
    assert hit.metadata["source"] == "docker.md"
    assert hit.metadata["chunk_id"] == "d1"
    assert hit.strategy == "mmr"
    assert hit.relevance_score == hit.score
    for key in (
        "chunk_id",
        "text",
        "source",
        "metadata",
        "score",
        "strategy",
        "original_score",
        "original_rank",
        "components",
    ):
        assert key in payload


def test_metadata_filter_is_applied(mmr_index) -> None:
    tmp, _ = mmr_index

    result = make_mmr(tmp).retrieve(
        "docker containers", top_k=3, filters={"category": "cloud"}
    )

    assert [hit.chunk_id for hit in result.hits] == ["aws"]
    assert result.hits[0].category == "cloud"
    assert result.filters == {"category": "cloud"}


def test_empty_collection_returns_a_reason_without_embedding(tmp_path: Path) -> None:
    index_dir = tmp_path / "empty-index"
    get_collection(index_dir, COLLECTION, create=True)
    embeddings = FixedEmbeddings()
    retriever = MMRRetriever(
        embeddings,
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
        min_score=0.0,
    )

    result = retriever.retrieve("docker containers", top_k=2)

    assert not result.has_results
    assert result.candidates_seen == 0
    assert result.reason and "empty" in result.reason.lower()
    assert embeddings.query_calls == []


def test_missing_index_raises_without_creating_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing-index"
    retriever = MMRRetriever(
        FixedEmbeddings(),
        index_dir=missing,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
        min_score=0.0,
    )

    with pytest.raises(SemanticRetrieverError, match="No index found"):
        retriever.retrieve("docker containers", top_k=2)

    assert not missing.exists()


def test_no_candidates_below_threshold_returns_a_reason(mmr_index) -> None:
    tmp, _ = mmr_index

    result = make_mmr(tmp).retrieve(
        "docker containers", top_k=2, min_score=0.99
    )

    assert not result.has_results
    assert result.reason and "close enough" in result.reason


# -- stored vector and embedding failures -----------------------------------


class StubSemantic:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, query=None, top_k=4, filters=None, min_score=None):
        return RetrieverResult(
            query=query or "",
            strategy="semantic",
            top_k=top_k,
            filters=filters,
            hits=list(self.hits),
        )


def stub_hits() -> list[RetrievalHit]:
    return [
        RetrievalHit(
            "d1",
            "docker text",
            "docker.md",
            0.9,
            "semantic",
            {"chunk_id": "d1", "source": "docker.md"},
        )
    ]


def test_stored_vector_read_failure_is_safe_and_redacted(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    class BrokenCollection:
        def get(self, **kwargs):
            raise RuntimeError(f"database locked with {SECRET}")

    import src.retrievers.mmr as mmr_module

    monkeypatch.setattr(
        mmr_module, "get_collection", lambda *args, **kwargs: BrokenCollection()
    )
    retriever = MMRRetriever(
        semantic_retriever=StubSemantic(stub_hits()),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(MMRRetrieverError) as info:
        retriever.retrieve("docker containers", top_k=1)

    assert SECRET not in str(info.value)
    assert "stored vectors" in str(info.value).lower()
    assert isinstance(info.value.__cause__, RuntimeError)
    assert all(SECRET not in record.getMessage() for record in caplog.records)


def test_missing_stored_vectors_raise_a_safe_error(
    tmp_path: Path, monkeypatch
) -> None:
    class EmptyCollection:
        def get(self, **kwargs):
            return {"ids": [], "embeddings": [], "metadatas": []}

    import src.retrievers.mmr as mmr_module

    monkeypatch.setattr(
        mmr_module, "get_collection", lambda *args, **kwargs: EmptyCollection()
    )
    retriever = MMRRetriever(
        semantic_retriever=StubSemantic(stub_hits()),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(MMRRetrieverError, match="stored vector"):
        retriever.retrieve("docker containers", top_k=1)


def test_invalid_stored_vector_raises_a_safe_error(
    tmp_path: Path, monkeypatch
) -> None:
    class BadVectorCollection:
        def get(self, **kwargs):
            return {
                "ids": ["d1"],
                "embeddings": [[float("nan"), 0.0]],
                "metadatas": [{"chunk_id": "d1"}],
            }

    import src.retrievers.mmr as mmr_module

    monkeypatch.setattr(
        mmr_module,
        "get_collection",
        lambda *args, **kwargs: BadVectorCollection(),
    )
    retriever = MMRRetriever(
        semantic_retriever=StubSemantic(stub_hits()),
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
    )

    with pytest.raises(MMRRetrieverError, match="invalid stored vector"):
        retriever.retrieve("docker containers", top_k=1)


def test_embedding_failure_is_safe_and_hides_provider_secret(mmr_index) -> None:
    tmp, _ = mmr_index
    embeddings = FixedEmbeddings(
        fail_query=PermissionError(f"bad key {SECRET}")
    )
    retriever = make_mmr(tmp, embeddings=embeddings)

    with pytest.raises(EmbeddingError) as info:
        retriever.retrieve("docker containers", top_k=2)

    assert SECRET not in str(info.value)
    assert "Gemini API key" in str(info.value)


# -- reuse and factory -------------------------------------------------------


def test_repeated_queries_reuse_embeddings_and_stored_vectors(
    mmr_index, monkeypatch
) -> None:
    tmp, _ = mmr_index
    embeddings = FixedEmbeddings()
    retriever = make_mmr(tmp, embeddings=embeddings)

    first = retriever.retrieve("docker containers", top_k=2)
    monkeypatch.setattr(
        retriever,
        "_collection",
        lambda: (_ for _ in ()).throw(
            AssertionError("stored vectors must be cached")
        ),
    )
    second = retriever.retrieve("docker containers", top_k=2)

    assert [h.chunk_id for h in first.hits] == [h.chunk_id for h in second.hits]
    assert embeddings.query_calls == ["docker containers"]


def test_factory_creates_mmr_retriever(mmr_index) -> None:
    tmp, _ = mmr_index
    retriever = create_retriever(
        "mmr",
        embeddings=FixedEmbeddings(),
        index_dir=tmp / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        min_score=0.0,
    )

    assert isinstance(retriever, MMRRetriever)
    result = retriever.retrieve("docker containers", top_k=2)
    assert [hit.chunk_id for hit in result.hits] == ["d1", "k8s"]


def test_hash_embeddings_work_with_mmr_on_a_real_index(tmp_path: Path) -> None:
    from tests.retriever_helpers import build_temp_index, topic_records

    index_dir, _, _ = build_temp_index(
        tmp_path, records=topic_records(), dim=64
    )
    retriever = MMRRetriever(
        HashEmbeddings(dim=64),
        index_dir=index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=tmp_path / "vectorstore",
        min_score=0.0,
    )

    result = retriever.retrieve("docker containers", top_k=3)

    assert result.strategy == "mmr"
    assert result.has_results
    assert result.hits[0].chunk_id == "docker::0000"
    assert len({hit.chunk_id for hit in result.hits}) == len(result.hits)
