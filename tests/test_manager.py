"""Offline tests for the retrieval manager and shared interface."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.retrievers import (
    BM25Retriever,
    HybridRetriever,
    HybridRetrieverError,
    MetadataRetriever,
    MMRRetriever,
    RETRIEVAL_STRATEGIES,
    RetrievalHit,
    RetrievalManager,
    RetrieverError,
    RetrieverResult,
    SemanticRetriever,
    TopKRetriever,
    create_retriever,
    normalize_strategy,
)
from src.vector_store import (
    InvalidCollectionNameError,
    InvalidFilterError,
    clear_vector_store_cache,
)
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import HashEmbeddings

SECRET = "AIzaSyVerySecretKey1234567890"


class StubRetriever:
    def __init__(self, *, result=None, error=None):
        self.result = result
        self.error = error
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
        if self.result is not None:
            return self.result
        return RetrieverResult(
            query=query or "",
            strategy="stub",
            top_k=top_k,
            filters=filters,
            hits=[
                RetrievalHit(
                    "stub::0000",
                    "stub text",
                    "stub.md",
                    0.9,
                    "stub",
                    {"chunk_id": "stub::0000", "source": "stub.md"},
                    source_path="data/devops/stub.md",
                    category="devops",
                )
            ],
        )


@pytest.fixture(scope="module")
def manager_index(tmp_path_factory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("manager")
    index_dir, _, _ = build_temp_index(
        tmp, records=topic_records(), dim=64
    )
    return tmp, index_dir


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_vector_store_cache()
    yield
    clear_vector_store_cache()


def make_manager(
    tmp: Path,
    index_dir: Path | None = None,
    *,
    embeddings=None,
    **kwargs,
) -> RetrievalManager:
    return RetrievalManager(
        embeddings=embeddings if embeddings is not None else HashEmbeddings(dim=64),
        chunks=topic_records(),
        index_dir=index_dir or tmp / "index",
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        **kwargs,
    )


# -- strategies and factory -------------------------------------------------


def test_manager_exposes_six_strategies_in_order(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    assert RETRIEVAL_STRATEGIES == (
        "bm25",
        "semantic",
        "topk",
        "metadata",
        "mmr",
        "hybrid",
    )
    assert manager.strategies == RETRIEVAL_STRATEGIES
    expected = {
        "bm25": BM25Retriever,
        "semantic": SemanticRetriever,
        "topk": TopKRetriever,
        "metadata": MetadataRetriever,
        "mmr": MMRRetriever,
        "hybrid": HybridRetriever,
    }
    for name, retriever_type in expected.items():
        assert isinstance(manager.get_retriever(name), retriever_type)


def test_factory_creates_all_six_retrievers(manager_index) -> None:
    tmp, index_dir = manager_index
    common = {
        "embeddings": HashEmbeddings(dim=64),
        "index_dir": index_dir,
        "collection_name": COLLECTION,
        "vectorstore_dir": tmp / "vectorstore",
    }
    expected = {
        "keyword": BM25Retriever,
        "bm25": BM25Retriever,
        "semantic": SemanticRetriever,
        "topk": TopKRetriever,
        "metadata": MetadataRetriever,
        "mmr": MMRRetriever,
        "hybrid": HybridRetriever,
    }
    for name, retriever_type in expected.items():
        if name in ("keyword", "bm25"):
            kwargs = {"chunks": topic_records()}
        elif name == "hybrid":
            kwargs = {**common, "chunks": topic_records()}
        else:
            kwargs = dict(common)
        assert isinstance(create_retriever(name, **kwargs), retriever_type)


def test_unknown_factory_strategy_is_rejected_without_echoing_input() -> None:
    with pytest.raises(ValueError, match="Unknown retrieval strategy") as info:
        create_retriever(f"bad-{SECRET}")
    assert SECRET not in str(info.value)

    with pytest.raises(ValueError, match="Choose a retrieval strategy"):
        create_retriever("")


# -- common interface -------------------------------------------------------


def test_common_interface_returns_consistent_results(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)
    expected_strategy = {
        "bm25": "keyword",
        "semantic": "semantic",
        "topk": "topk",
        "mmr": "mmr",
        "hybrid": "hybrid",
    }

    for name, strategy_label in expected_strategy.items():
        options = {"min_score": 0.0} if name == "semantic" else {}
        via_retrieve = manager.retrieve(
            "docker containers", top_k=3, strategy=name, **options
        )
        via_method = getattr(manager, name)(
            "docker containers", top_k=3, **options
        )
        for result in (via_retrieve, via_method):
            assert isinstance(result, RetrieverResult)
            assert result.strategy == strategy_label
            assert result.query == "docker containers"
            assert result.top_k == 3
            assert result.has_results
            assert len({hit.chunk_id for hit in result.hits}) == len(result.hits)
            assert result.details["technologies"] == ["docker"]
            assert "containers" in result.details["domains"]
            assert result.details["query_type"] in (
                "general",
                "definition",
                "how_to",
                "comparison",
                "troubleshooting",
                "command",
            )
            payload = result.as_dict()
            for key in ("query", "strategy", "hits", "details", "partial"):
                assert key in payload


def test_metadata_strategy_through_manager(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    direct = manager.metadata(filters={"category": "cloud"}, top_k=2)
    via_retrieve = manager.retrieve(
        None, top_k=2, filters={"category": "cloud"}, strategy="metadata"
    )

    for result in (direct, via_retrieve):
        assert result.strategy == "metadata"
        assert result.has_results
        assert all(hit.category == "cloud" for hit in result.hits)
        assert result.filters == {"category": "cloud"}

    with_query = manager.metadata(
        "  Cloud   regions  ", filters={"category": "cloud"}, top_k=2
    )
    assert with_query.query == "Cloud regions"
    assert with_query.details["domains"] == ["cloud"]


def test_metadata_semantic_combined_through_manager(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    result = manager.metadata(
        "Amazon EC2 instance",
        filters={"category": "cloud"},
        semantic=True,
        top_k=2,
    )
    via_retrieve = manager.retrieve(
        "Amazon EC2 instance",
        filters={"category": "cloud"},
        strategy="metadata",
        semantic=True,
        top_k=2,
    )

    for item in (result, via_retrieve):
        assert item.strategy == "metadata+semantic"
        assert item.has_results
        assert all(hit.category == "cloud" for hit in item.hits)
        assert item.details["technologies"] == ["aws"]
        assert "cloud" in item.details["domains"]


def test_search_alias_and_default_top_k(manager_index) -> None:
    tmp, index_dir = manager_index
    default_manager = make_manager(tmp, index_dir)
    two_manager = make_manager(tmp, index_dir, default_top_k=2)

    query = "docker kubernetes aws linux terraform"
    assert len(default_manager.bm25(query).hits) == 4
    assert default_manager.bm25(query).top_k == 4
    assert two_manager.bm25(query).top_k == 2
    assert len(two_manager.bm25(query).hits) == 2
    alias = default_manager.search(
        query, top_k=2, strategy="bm25"
    )
    assert len(alias.hits) == 2
    assert alias.strategy == "keyword"


def test_strategy_aliases_and_case(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    assert normalize_strategy("BM25") == "bm25"
    assert normalize_strategy(" keyword ") == "bm25"
    assert normalize_strategy("TopK") == "topk"
    assert manager.retrieve("docker", strategy="KEYWORD").strategy == "keyword"
    assert manager.retrieve("docker", strategy=" bm25 ").strategy == "keyword"


@pytest.mark.parametrize("strategy", ["", "   ", None, 12, "unknown"])
def test_invalid_strategy_is_rejected(strategy) -> None:
    with pytest.raises(ValueError):
        normalize_strategy(strategy)
    with pytest.raises(ValueError):
        RetrievalManager().retrieve("docker", strategy=strategy)


def test_unknown_strategy_error_does_not_echo_secret() -> None:
    with pytest.raises(ValueError) as info:
        normalize_strategy(f"bad {SECRET}")
    assert SECRET not in str(info.value)


# -- input and option validation --------------------------------------------


def test_invalid_query_is_rejected_before_retriever_creation(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    with pytest.raises(ValueError):
        manager.retrieve("", strategy="bm25")
    with pytest.raises(ValueError):
        manager.mmr("???", top_k=2)
    with pytest.raises(ValueError):
        manager.hybrid(None, top_k=2)

    assert manager._retrievers == {}


@pytest.mark.parametrize("top_k", [0, -1, 101, "3", 2.5, True])
def test_invalid_top_k_is_rejected(manager_index, top_k) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    with pytest.raises(ValueError, match="top_k"):
        manager.retrieve("docker", top_k=top_k, strategy="bm25")


@pytest.mark.parametrize(
    "filters",
    [
        {"unknown_field": "x"},
        {"$where": "true"},
        {"category": {"$ne": "cloud"}},
    ],
)
def test_invalid_filter_is_rejected(manager_index, filters) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    with pytest.raises(InvalidFilterError):
        manager.semantic("docker", filters=filters)

    assert manager._retrievers == {}


def test_metadata_requires_filter_and_valid_semantic_flag(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    with pytest.raises(ValueError, match="at least one metadata filter"):
        manager.metadata("docker")
    with pytest.raises(ValueError, match="at least one metadata filter"):
        manager.metadata("docker", filters={})
    with pytest.raises(ValueError, match="semantic must be True or False"):
        manager.metadata("docker", filters={"category": "cloud"}, semantic="yes")
    with pytest.raises(ValueError):
        manager.metadata(None, filters={"category": "cloud"}, semantic=True)
    with pytest.raises(ValueError, match="query must be text or None"):
        manager.metadata(123, filters={"category": "cloud"})


def test_invalid_manager_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="default_top_k"):
        RetrievalManager(default_top_k=0)
    with pytest.raises(ValueError, match="max_top_k"):
        RetrievalManager(max_top_k=101)
    with pytest.raises(ValueError, match="default_top_k must not be greater"):
        RetrievalManager(default_top_k=10, max_top_k=5)
    with pytest.raises(InvalidCollectionNameError):
        RetrievalManager(collection_name="bad name!")


def test_strategy_options_are_validated() -> None:
    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        RetrievalManager(strategy_options={"unknown": {}})
    with pytest.raises(ValueError, match="must be a mapping"):
        RetrievalManager(strategy_options=["mmr"])
    with pytest.raises(ValueError, match="Unknown option"):
        RetrievalManager(strategy_options={"mmr": {"gamma": 1}})
    with pytest.raises(ValueError, match="must be a mapping"):
        RetrievalManager(strategy_options={"mmr": 5})
    with pytest.raises(ValueError, match="more than once"):
        RetrievalManager(
            strategy_options={"keyword": {}, "bm25": {}}
        )


def test_strategy_options_are_passed_to_retrievers(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(
        tmp,
        index_dir,
        strategy_options={
            "mmr": {"lambda_param": 0.0, "candidate_k": 5},
            "hybrid": {
                "keyword_weight": 2.0,
                "semantic_weight": 1.0,
                "rrf_k": 10,
                "candidate_k": 6,
            },
            "bm25": {"k1": 0.5, "b": 0.5, "min_score": 0.0},
        },
    )
    bm25 = manager.get_retriever("bm25")
    assert isinstance(bm25, BM25Retriever)
    assert bm25.index.k1 == 0.5
    assert bm25.index.b == 0.5

    mmr_result = manager.mmr("docker containers", top_k=2)
    assert mmr_result.details["lambda_param"] == 0.0
    assert mmr_result.details["candidate_k"] == 5

    hybrid_result = manager.hybrid("docker containers", top_k=2)
    assert hybrid_result.details["keyword_weight"] == 2.0
    assert hybrid_result.details["semantic_weight"] == 1.0
    assert hybrid_result.details["rrf_k"] == 10.0
    assert hybrid_result.details["candidate_k"] == 6
    assert hybrid_result.has_results


def test_invalid_strategy_option_value_fails_on_creation(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(
        tmp,
        index_dir,
        strategy_options={"mmr": {"lambda_param": 2.0}},
    )

    with pytest.raises(ValueError, match="lambda_param"):
        manager.get_retriever("mmr")
    with pytest.raises(ValueError, match="lambda_param"):
        manager.mmr("docker containers", top_k=2)


def test_unknown_call_option_is_rejected(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    with pytest.raises(ValueError, match="Unknown option"):
        manager.retrieve("docker", strategy="mmr", gamma=1.0)
    with pytest.raises(ValueError, match="Unknown option"):
        manager.retrieve("docker", strategy="bm25", mystery=True)


def test_per_call_options_override_defaults(manager_index) -> None:
    tmp, index_dir = manager_index
    manager = make_manager(tmp, index_dir)

    pure = manager.mmr("docker containers", top_k=2, lambda_param=1.0)
    diverse = manager.mmr(
        "docker containers", top_k=2, lambda_param=0.0, candidate_k=5
    )

    assert pure.details["lambda_param"] == 1.0
    assert [hit.chunk_id for hit in pure.hits] == ["docker::0000", "kubernetes::0000"]
    assert diverse.details["lambda_param"] == 0.0
    assert diverse.details["candidate_k"] == 5
    assert diverse.hits[0].chunk_id == "docker::0000"

    keyword_only = manager.hybrid(
        "docker containers", top_k=2, semantic_weight=0.0
    )
    assert keyword_only.details["semantic_weight"] == 0.0
    assert keyword_only.has_results
    assert all(
        hit.components["semantic_rank"] is None for hit in keyword_only.hits
    )


# -- injected retrievers and caching ----------------------------------------


def test_injected_retrievers_take_priority_and_get_query_analysis() -> None:
    stub = StubRetriever()
    manager = RetrievalManager(retrievers={"mmr": stub})

    result = manager.mmr("  How   does\tDocker work? ", top_k=2)
    retrieved = manager.get_retriever("mmr")

    assert retrieved is stub
    assert stub.calls[0]["query"] == "How does Docker work?"
    assert stub.calls[0]["top_k"] == 2
    assert result.details["technologies"] == ["docker"]
    assert result.details["domains"] == ["devops", "containers"]
    assert result.details["query_type"] == "how_to"
    assert [hit.chunk_id for hit in result.hits] == ["stub::0000"]


def test_invalid_injected_retrievers_are_rejected() -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        RetrievalManager(retrievers=["not", "a", "mapping"])
    with pytest.raises(ValueError, match="retrieve method"):
        RetrievalManager(retrievers={"mmr": object()})
    with pytest.raises(ValueError, match="more than once"):
        RetrievalManager(
            retrievers={
                "keyword": StubRetriever(),
                "bm25": StubRetriever(),
            }
        )
    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        RetrievalManager(retrievers={"nope": StubRetriever()})


def test_invalid_result_from_injected_retriever_is_rejected() -> None:
    manager = RetrievalManager(
        retrievers={"mmr": StubRetriever(result="wrong")}
    )

    with pytest.raises(RetrieverError, match="unexpected result"):
        manager.mmr("docker", top_k=2)


def test_manager_caches_retrievers_and_reuses_embeddings(manager_index) -> None:
    tmp, index_dir = manager_index
    embeddings = HashEmbeddings(dim=64)
    manager = make_manager(tmp, index_dir, embeddings=embeddings)

    first_bm25 = manager.get_retriever("bm25")
    assert manager.get_retriever("bm25") is first_bm25

    manager.semantic("docker containers", top_k=2)
    manager.semantic("docker containers", top_k=3)

    assert embeddings.query_calls == ["docker containers"]
    assert manager.get_retriever("semantic") is manager.get_retriever(
        "semantic"
    )


# -- failure behaviour through the manager ----------------------------------


def test_hybrid_missing_index_raises_or_degrades(manager_index) -> None:
    tmp, _ = manager_index
    missing = tmp / "missing-index"
    strict = RetrievalManager(
        embeddings=HashEmbeddings(dim=64),
        chunks=topic_records(),
        index_dir=missing,
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
    )

    with pytest.raises(HybridRetrieverError):
        strict.hybrid("docker containers", top_k=3)
    assert not missing.exists()

    degraded = RetrievalManager(
        embeddings=HashEmbeddings(dim=64),
        chunks=topic_records(),
        index_dir=missing,
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
        strategy_options={"hybrid": {"allow_partial": True}},
    ).hybrid("docker containers", top_k=3)

    assert degraded.partial is True
    assert degraded.details["failed_strategies"] == ["semantic"]
    assert degraded.has_results
    assert degraded.warnings


def test_hybrid_degrade_through_generic_retrieve(manager_index) -> None:
    tmp, _ = manager_index
    missing = tmp / "missing-index-2"
    manager = RetrievalManager(
        embeddings=HashEmbeddings(dim=64),
        chunks=topic_records(),
        index_dir=missing,
        collection_name=COLLECTION,
        vectorstore_dir=tmp / "vectorstore",
    )

    result = manager.retrieve(
        "docker containers",
        top_k=3,
        strategy="hybrid",
        allow_partial=True,
    )

    assert result.partial is True
    assert result.has_results
    assert result.details["failed_strategies"] == ["semantic"]


def test_week1_and_stage2_imports_remain_available() -> None:
    from src.retrieval import (
        RetrievalResult,
        Retriever,
        validate_question,
    )
    from src.retrievers import get_retriever

    assert validate_question("  What is Docker?  ") == "What is Docker?"
    assert Retriever is not None
    assert RetrievalResult is not None
    assert isinstance(get_retriever("keyword", chunks=topic_records()), BM25Retriever)
