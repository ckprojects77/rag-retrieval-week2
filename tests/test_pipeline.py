"""Day 5 end-to-end pipeline tests (offline, temporary ChromaDB, fake LLM)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.common import MissingAPIKeyError
from src.embeddings import EmbeddingError
from src.generation.answer_generator import (
    INSUFFICIENT_MESSAGE,
    AnswerGenerator,
    GenerationError,
)
from src.generation.pipeline import CloudOpsPipeline
from src.generation.token_manager import TokenManager
from src.retrievers.base import RetrieverError
from src.vector_store import InvalidCollectionNameError, InvalidFilterError
from tests.day5_helpers import six_strategy_results
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import FakeLLM, HashEmbeddings

FAKE_SECRET = "AIzaSyA1234567890abcdefghijklmnop"

GOOD_REPLY = """## Answer
Docker containers run Docker images [1]. Use `docker run` to start a container [1].

## Key points
- A container runs an image [1].
- A Dockerfile builds an image [1].

## Explanation
Docker packages an application and its dependencies into an image [1].

## Examples
`docker run` starts a container from an image [1].

## Advantages
Containers start quickly [1].

## Disadvantages
Data inside a container can be lost [1].

## Real-world use cases
Run the same application on a laptop and a server [1].
"""


@pytest.fixture
def env(tmp_path: Path):
    records = topic_records()
    index_dir, chunks_path, embeddings = build_temp_index(
        tmp_path,
        records=records,
        dim=64,
    )
    return SimpleNamespace(
        tmp_path=tmp_path,
        index_dir=index_dir,
        chunks_path=chunks_path,
        embeddings=embeddings,
        vectorstore_dir=tmp_path / "vectorstore",
    )


def make_pipeline(env, *, reply: str = GOOD_REPLY, llm=None, **kwargs):
    token_manager = TokenManager()
    fake = llm or FakeLLM(reply=reply)
    generator = AnswerGenerator(llm=fake, token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        embeddings=env.embeddings,
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
        **kwargs,
    )
    return pipeline, fake


@pytest.mark.parametrize(
    ("strategy", "query", "kwargs"),
    [
        ("bm25", "Explain Docker containers", {}),
        ("semantic", "Explain Docker containers", {}),
        ("topk", "Explain Docker containers", {}),
        ("metadata", "cloud infrastructure", {"category": "cloud"}),
        ("mmr", "Explain Docker containers", {}),
        ("hybrid", "Explain Docker containers", {}),
    ],
)
def test_all_six_strategies_run_end_to_end(
    env,
    strategy: str,
    query: str,
    kwargs: dict,
) -> None:
    pipeline, fake = make_pipeline(env)

    result = pipeline.run(
        query,
        strategy=strategy,
        top_k=4,
        response_length="detailed",
        **kwargs,
    )

    assert result.strategy == strategy
    assert result.hits
    assert result.context.segments
    assert result.answer.insufficient is False
    assert result.answer.main_answer
    assert result.citations
    assert result.citations[0].number == 1
    assert result.citations[0].chunk_id == result.context.segments[0].chunk_id
    assert result.related_concepts
    assert result.learning_resources
    assert len(fake.prompts) == 1
    assert set(result.timings) == {
        "retrieval",
        "rerank",
        "context",
        "generation",
        "recommendations",
        "total",
    }
    assert result.timings["total"] >= 0
    assert result.token_usage["context_tokens"] == result.context.total_tokens
    assert result.response_length == "detailed"


def test_reranking_is_applied_where_appropriate(env) -> None:
    pipeline, _ = make_pipeline(env)

    topk = pipeline.run("Explain Docker containers", strategy="topk", top_k=4)
    mmr = pipeline.run("Explain Docker containers", strategy="mmr", top_k=4)
    hybrid = pipeline.run("containers", strategy="hybrid", top_k=4)
    bm25 = pipeline.run("containers", strategy="bm25", top_k=4)
    metadata = pipeline.run(
        "cloud infrastructure", strategy="metadata", category="cloud", top_k=4
    )

    assert len(topk.hits) > 1
    assert len(mmr.hits) > 1
    assert topk.reranked is True
    assert mmr.reranked is True
    assert hybrid.reranked is True
    assert bm25.reranked is False
    assert metadata.reranked is False
    assert topk.retrieval.details["reranked"] is True
    assert bm25.retrieval.details["reranked"] is False
    for hit in topk.hits:
        assert hit.original_score is not None
        assert hit.original_rank is not None
    for citation in topk.citations:
        assert citation.original_score is not None


def test_reranking_can_be_disabled(env) -> None:
    pipeline, _ = make_pipeline(env)
    result = pipeline.run(
        "Explain Docker containers",
        strategy="semantic",
        top_k=4,
        rerank=False,
    )
    assert result.reranked is False
    assert result.retrieval.details["reranked"] is False


def test_single_retrieval_and_no_repeated_embedding_calls(env) -> None:
    pipeline, fake = make_pipeline(env)

    first = pipeline.run("Explain Docker containers", strategy="semantic", top_k=4)
    calls_after_first = len(env.embeddings.query_calls)
    retriever_first = pipeline._manager.get_retriever("semantic")
    second = pipeline.run("Explain Docker containers", strategy="semantic", top_k=4)
    retriever_second = pipeline._manager.get_retriever("semantic")

    assert calls_after_first == 1
    assert len(env.embeddings.query_calls) == 1
    assert retriever_first is retriever_second
    assert len(fake.prompts) == 2
    assert first.context.segments and second.context.segments


def test_context_budget_follows_response_length(env) -> None:
    pipeline, _ = make_pipeline(env)

    short = pipeline.run("Explain Docker containers", strategy="mmr", response_length="short")
    deep = pipeline.run("Explain Docker containers", strategy="mmr", response_length="deep_dive")

    assert short.context.token_budget == 900
    assert deep.context.token_budget == 3200
    assert short.context.total_tokens <= 900
    assert deep.context.total_tokens <= 3200
    assert short.answer.max_answer_tokens < deep.answer.max_answer_tokens
    assert short.response_length == "short"
    assert deep.response_length == "deep_dive"


def test_custom_response_length_uses_custom_tokens(env) -> None:
    pipeline, fake = make_pipeline(env)
    result = pipeline.run(
        "Explain Docker containers",
        strategy="bm25",
        response_length="custom",
        custom_tokens=250,
    )
    assert result.response_length == "custom"
    assert result.custom_tokens == 250
    assert result.answer.max_answer_tokens == 250
    assert "Write at most 250 tokens" in fake.prompts[0]


def test_empty_retrieval_returns_insufficient_without_model_call(env) -> None:
    pipeline, fake = make_pipeline(env)

    result = pipeline.run("zzzqqq unsupportedtoken", strategy="bm25", top_k=4)

    assert result.hits == []
    assert result.context.empty is True
    assert result.answer.insufficient is True
    assert result.answer.text == INSUFFICIENT_MESSAGE
    assert result.citations == []
    assert result.related_concepts == []
    assert result.learning_resources == []
    assert fake.prompts == []
    assert result.reason


def test_unsupported_topic_does_not_invent_concepts_or_resources(env) -> None:
    pipeline, fake = make_pipeline(env)

    result = pipeline.run("How do I bake sourdough bread at home?", strategy="bm25")

    assert result.answer.insufficient is True
    assert result.related_concepts == []
    assert result.learning_resources == []
    assert fake.prompts == []


def test_model_refusal_produces_no_sources(env) -> None:
    pipeline, fake = make_pipeline(env, reply=INSUFFICIENT_MESSAGE)
    result = pipeline.run("Explain Docker containers", strategy="bm25")

    assert result.hits
    assert len(fake.prompts) == 1
    assert result.answer.insufficient is True
    assert result.answer.text == INSUFFICIENT_MESSAGE
    assert result.citations == []


def test_category_and_source_filters_reach_retrieval(env) -> None:
    pipeline, _ = make_pipeline(env)

    cloud = pipeline.run(
        "Amazon AWS EC2 instances",
        strategy="bm25",
        category="cloud",
    )
    source = pipeline.run(
        "Docker containers",
        strategy="bm25",
        source="docker.md",
    )
    none = pipeline.run(
        "Docker containers",
        strategy="bm25",
        category="cloud",
    )

    assert cloud.filters == {"category": "cloud"}
    assert cloud.hits and all(hit.category == "cloud" for hit in cloud.hits)
    assert source.filters == {"source": "docker.md"}
    assert source.hits and all(hit.source == "docker.md" for hit in source.hits)
    assert none.filters == {"category": "cloud"}
    assert none.answer.insufficient is True


def test_metadata_strategy_requires_filter(env) -> None:
    pipeline, fake = make_pipeline(env)
    with pytest.raises(ValueError, match="category or source filter"):
        pipeline.run("cloud infrastructure", strategy="metadata")
    assert fake.prompts == []


def test_invalid_inputs_are_rejected_before_retrieval(env) -> None:
    pipeline, fake = make_pipeline(env)

    with pytest.raises(ValueError, match="question is empty"):
        pipeline.run("   ", strategy="bm25")
    with pytest.raises(ValueError, match="only symbols"):
        pipeline.run("???", strategy="bm25")
    with pytest.raises(ValueError, match="too long"):
        pipeline.run("docker " * 250, strategy="bm25")
    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        pipeline.run("Explain Docker", strategy="not-a-strategy")
    with pytest.raises(ValueError, match="top_k"):
        pipeline.run("Explain Docker", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        pipeline.run("Explain Docker", top_k=101)
    with pytest.raises(ValueError, match="top_k"):
        pipeline.run("Explain Docker", top_k=True)
    with pytest.raises(ValueError, match="top_k"):
        pipeline.run("Explain Docker", top_k="4")
    with pytest.raises(InvalidFilterError):
        pipeline.run("Explain Docker", filters={"not_allowed": "x"})
    with pytest.raises(InvalidFilterError):
        pipeline.run("Explain Docker", filters=["category=cloud"])
    with pytest.raises(ValueError, match="category filter"):
        pipeline.run("Explain Docker", category=123)
    with pytest.raises(ValueError, match="response length"):
        pipeline.run("Explain Docker", response_length="huge")
    with pytest.raises(ValueError, match="custom_tokens"):
        pipeline.run("Explain Docker", response_length="custom")
    with pytest.raises(ValueError, match="Custom response length"):
        pipeline.run("Explain Docker", response_length="custom", custom_tokens=10)
    with pytest.raises(ValueError, match="rerank"):
        pipeline.run("Explain Docker", rerank="yes")
    assert fake.prompts == []


def test_empty_source_filter_is_ignored(env) -> None:
    pipeline, _ = make_pipeline(env)
    result = pipeline.run("Docker containers", strategy="bm25", source="  ")
    assert result.filters is None
    assert result.hits


def test_missing_api_key_for_semantic_strategy(env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    token_manager = TokenManager()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
    )
    with pytest.raises(MissingAPIKeyError) as info:
        pipeline.run("Explain Docker containers", strategy="semantic")
    message = str(info.value)
    assert "GEMINI_API_KEY" in message
    assert "BM25" in message


def test_bm25_works_without_api_key(env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    token_manager = TokenManager()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
    )
    result = pipeline.run("Explain Docker containers", strategy="bm25")
    assert result.hits
    assert result.answer.insufficient is False
    assert result.answer.citations


def test_missing_api_key_for_answer_generation(env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    pipeline = CloudOpsPipeline(
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
    )
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        pipeline.run("Explain Docker containers", strategy="bm25")


def test_hybrid_without_key_returns_partial_bm25_results(env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    token_manager = TokenManager()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
        hybrid_allow_partial=True,
    )
    result = pipeline.run("Explain Docker containers", strategy="hybrid")

    assert result.partial is True
    assert result.hits
    assert result.answer.insufficient is False
    assert result.warnings
    assert any("semantic" in warning.lower() and "API key" in warning for warning in result.warnings)
    assert result.retrieval.details["failed_strategies"] == ["semantic"]


def test_hybrid_without_key_and_without_partial_raises(env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    token_manager = TokenManager()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
        hybrid_allow_partial=False,
    )
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        pipeline.run("Explain Docker containers", strategy="hybrid")


def test_hybrid_partial_on_embedding_failure(env) -> None:
    class FailingEmbeddings(HashEmbeddings):
        def embed_query(self, text, **kwargs):
            raise RuntimeError(f"provider failed key={FAKE_SECRET}")

        def embed_documents(self, texts, **kwargs):
            raise RuntimeError(f"provider failed key={FAKE_SECRET}")

    token_manager = TokenManager()
    fake = FakeLLM(reply=GOOD_REPLY)
    generator = AnswerGenerator(llm=fake, token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        embeddings=FailingEmbeddings(dim=64),
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
        hybrid_allow_partial=True,
    )
    result = pipeline.run("Explain Docker containers", strategy="hybrid")

    assert result.partial is True
    assert result.hits
    assert result.retrieval.details["failed_strategies"] == ["semantic"]
    assert all(FAKE_SECRET not in warning for warning in result.warnings)


def test_missing_index_gives_clear_error(env) -> None:
    token_manager = TokenManager()
    generator = AnswerGenerator(
        llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager
    )
    pipeline = CloudOpsPipeline(
        embeddings=HashEmbeddings(dim=64),
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.tmp_path / "missing_index",
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
    )
    with pytest.raises(RetrieverError, match="No index found"):
        pipeline.run("Explain Docker containers", strategy="semantic")


def test_embedding_failure_is_safe(env, caplog) -> None:
    class FailingEmbeddings(HashEmbeddings):
        def embed_query(self, text, **kwargs):
            raise RuntimeError(f"provider boom key={FAKE_SECRET}")

    token_manager = TokenManager()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=token_manager)
    pipeline = CloudOpsPipeline(
        embeddings=FailingEmbeddings(dim=64),
        chunks=env.chunks_path,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        token_manager=token_manager,
        answer_generator=generator,
    )
    with caplog.at_level(logging.WARNING, logger="src.embeddings"):
        with pytest.raises(EmbeddingError) as info:
            pipeline.run("Explain Docker containers", strategy="semantic")
    assert FAKE_SECRET not in str(info.value)
    for record in caplog.records:
        assert FAKE_SECRET not in record.getMessage()


def test_generation_failure_is_safe(env, caplog) -> None:
    fake = FakeLLM(error=RuntimeError(f"model failed key={FAKE_SECRET}"))
    pipeline, _ = make_pipeline(env, llm=fake)

    with caplog.at_level(logging.WARNING, logger="src.generation.answer_generator"):
        with pytest.raises(GenerationError) as info:
            pipeline.run("Explain Docker containers", strategy="bm25")

    assert FAKE_SECRET not in str(info.value)
    assert "[redacted]" in str(info.value)
    assert len(fake.prompts) == 1
    for record in caplog.records:
        assert FAKE_SECRET not in record.getMessage()


def test_as_dict_is_json_safe_and_hides_secrets(env) -> None:
    pipeline, _ = make_pipeline(env)
    result = pipeline.run(
        f"Explain Docker containers with key {FAKE_SECRET}",
        strategy="bm25",
    )
    data = result.as_dict()
    encoded = json.dumps(data)
    assert FAKE_SECRET not in encoded
    assert "[redacted]" in encoded
    assert data["strategy"] == "bm25"
    assert data["answer"]["text"]
    assert data["context"]["segments"]
    assert data["citations"]
    assert data["timings_ms"]["total"] >= 0
    assert data["token_usage"]["context_tokens"] >= 0
    assert result.question == result.answer.question or FAKE_SECRET not in result.question
    assert result.answer.question == result.question


def test_constructor_validates_options(env) -> None:
    with pytest.raises(InvalidCollectionNameError, match="collection"):
        CloudOpsPipeline(collection_name="x")
    with pytest.raises(ValueError, match="rerank_strategies"):
        CloudOpsPipeline(rerank_strategies="semantic")
    with pytest.raises(ValueError, match="rerank_strategies"):
        CloudOpsPipeline(rerank_strategies=["not-a-strategy"])
    with pytest.raises(ValueError, match="rerank_enabled"):
        CloudOpsPipeline(rerank_enabled="yes")
    with pytest.raises(ValueError, match="hybrid_allow_partial"):
        CloudOpsPipeline(hybrid_allow_partial=1)
    with pytest.raises(ValueError, match="Unknown response length"):
        TokenManager(default_length="nope")


def test_injected_manager_and_default_strategy_list(env) -> None:
    pipeline, _ = make_pipeline(env)
    assert pipeline.strategies == ("bm25", "semantic", "topk", "metadata", "mmr", "hybrid")
    result = pipeline.run("Docker containers")
    assert result.strategy == "hybrid"


def test_six_strategy_reference_results_build_context() -> None:
    from src.generation.context_builder import build_context

    bundle = build_context(six_strategy_results())
    assert len(bundle.segments) == 6
    assert {segment.strategy for segment in bundle.segments} == set(pipeline_strategy_names())


def pipeline_strategy_names():
    return ("bm25", "semantic", "topk", "metadata", "mmr", "hybrid")
