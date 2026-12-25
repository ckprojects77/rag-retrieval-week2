"""Day 6 error-handling audit tests.

Each test checks one failure path a user can meet: missing or invalid input,
missing API key, missing or corrupt index, dimension mismatch, model failure,
empty context and missing learning resources. All tests are offline.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.common import MissingAPIKeyError
from src.embeddings import EmbeddingDimensionError
from src.generation.answer_generator import (
    INSUFFICIENT_MESSAGE,
    AnswerGenerator,
    GenerationError,
)
from src.generation.context_builder import build_context
from src.generation.pipeline import CloudOpsPipeline
from src.indexing import ChunksFileError
from src.retrievers import BM25Retriever, RetrieverError
from src.vector_store import InvalidFilterError, VectorStoreError
from tests.day5_helpers import make_bundle
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import FakeLLM, HashEmbeddings

GOOD_REPLY = (
    "## Answer\n\n"
    "Docker containers run Docker images [1]. Use docker run to start a container [1].\n"
)


@pytest.fixture
def small_env(tmp_path: Path):
    index_dir, chunks_path, embeddings = build_temp_index(
        tmp_path,
        records=topic_records(),
        dim=64,
        collection_name=COLLECTION,
    )
    return SimpleNamespace(
        tmp_path=tmp_path,
        index_dir=index_dir,
        chunks_path=chunks_path,
        embeddings=embeddings,
        vectorstore_dir=tmp_path / "vectorstore",
    )


def make_pipeline(env, *, llm=None, **kwargs):
    fake = llm or FakeLLM(reply=GOOD_REPLY)
    options = dict(
        embeddings=env.embeddings,
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        answer_generator=AnswerGenerator(llm=fake),
    )
    options.update(kwargs)
    return CloudOpsPipeline(**options), fake


# -- invalid user input ------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "???", "a" * 1001, 123])
def test_invalid_questions_are_rejected_before_the_model_is_called(
    small_env,
    question,
) -> None:
    pipeline = CloudOpsPipeline(
        embeddings=small_env.embeddings,
        llm=FakeLLM(reply=GOOD_REPLY),
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
    )
    with pytest.raises(ValueError):
        pipeline.run(question, strategy="bm25")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "not-a-strategy"},
        {"top_k": 0},
        {"top_k": 1000},
        {"response_length": "huge"},
        {"response_length": "custom"},
        {"response_length": "custom", "custom_tokens": 10},
        {"rerank": "yes"},
    ],
)
def test_invalid_options_are_rejected_before_the_model_is_called(
    small_env,
    kwargs,
) -> None:
    pipeline, fake = make_pipeline(small_env)

    with pytest.raises(ValueError):
        pipeline.run("Explain Docker containers", **kwargs)
    assert fake.prompts == []


def test_invalid_filters_and_missing_metadata_filter_are_rejected(small_env) -> None:
    pipeline, fake = make_pipeline(small_env)

    with pytest.raises(InvalidFilterError):
        pipeline.run(
            "Explain Docker containers",
            strategy="bm25",
            filters={"unknown_field": "x"},
        )
    with pytest.raises(ValueError, match="category or source filter"):
        pipeline.run("Explain Docker containers", strategy="metadata")
    assert fake.prompts == []


# -- missing API keys --------------------------------------------------------


def test_missing_api_key_for_semantic_strategy_is_reported(small_env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    pipeline = CloudOpsPipeline(
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
        answer_generator=AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY)),
    )

    with pytest.raises(MissingAPIKeyError) as info:
        pipeline.run("Explain Docker containers", strategy="semantic")
    message = str(info.value)
    assert "GEMINI_API_KEY" in message
    assert "BM25" in message


def test_bm25_still_works_without_an_api_key(small_env, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    pipeline = CloudOpsPipeline(
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
        answer_generator=AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY)),
    )

    result = pipeline.run("Explain Docker containers", strategy="bm25")

    assert result.hits
    assert result.answer.insufficient is False
    assert result.answer.citations


def test_missing_api_key_for_generation_is_reported(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    generator = AnswerGenerator()

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        generator.generate("Explain Docker containers", make_bundle())


# -- missing, corrupt or incompatible index ---------------------------------


def test_missing_index_folder_gives_a_clear_error(small_env) -> None:
    pipeline, _ = make_pipeline(
        small_env,
        index_dir=small_env.tmp_path / "missing_index",
    )
    missing = small_env.tmp_path / "missing_index"

    with pytest.raises(RetrieverError, match="No index found"):
        pipeline.run("Explain Docker containers", strategy="semantic")
    assert not missing.exists()


def test_corrupt_index_metadata_gives_a_safe_error(small_env) -> None:
    store_dir = small_env.tmp_path / "corrupt_store"
    store_dir.mkdir()
    (store_dir / "index_metadata.json").write_text(
        "{not valid json",
        encoding="utf-8",
    )
    pipeline, _ = make_pipeline(small_env, vectorstore_dir=store_dir)

    with pytest.raises(VectorStoreError):
        pipeline.run("Explain Docker containers", strategy="semantic")


def test_embedding_dimension_mismatch_is_reported(small_env) -> None:
    pipeline = CloudOpsPipeline(
        embeddings=HashEmbeddings(dim=32),
        llm=FakeLLM(reply=GOOD_REPLY),
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
        check_index_metadata=False,
    )

    with pytest.raises(EmbeddingDimensionError, match="stores 64"):
        pipeline.run("Explain Docker containers", strategy="semantic")


def test_missing_or_empty_chunks_file_is_reported(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ChunksFileError, match="not found"):
        BM25Retriever(chunks_path=missing)
    assert not missing.exists()

    empty = tmp_path / "empty.jsonl"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(ChunksFileError):
        BM25Retriever(chunks_path=empty)


# -- generation failure and empty context ------------------------------------


def test_generation_failure_propagates_as_safe_generation_error(small_env) -> None:
    secret = "ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    pipeline, _ = make_pipeline(
        small_env,
        llm=FakeLLM(error=RuntimeError(f"provider failed key={secret}")),
    )

    with pytest.raises(GenerationError) as info:
        pipeline.run("Explain Docker containers", strategy="bm25")
    message = str(info.value)
    assert "model failed" in message
    assert secret not in message
    assert "[redacted]" in message


def test_empty_context_returns_insufficient_answer_without_model_call() -> None:
    fake = FakeLLM(reply=GOOD_REPLY)
    generator = AnswerGenerator(llm=fake)
    bundle = build_context(None)

    answer = generator.generate("Explain Docker containers", bundle)

    assert bundle.empty
    assert answer.insufficient is True
    assert answer.text == INSUFFICIENT_MESSAGE
    assert answer.citations == []
    assert answer.prompt_tokens_estimate == 0
    assert fake.prompts == []


def test_unrelated_question_returns_insufficient_answer_and_no_resources(
    small_env,
) -> None:
    pipeline, fake = make_pipeline(small_env)

    result = pipeline.run("How do I bake sourdough bread?", strategy="bm25")

    assert result.hits == []
    assert result.context.empty
    assert result.answer.insufficient is True
    assert result.answer.text == INSUFFICIENT_MESSAGE
    assert result.answer.citations == []
    assert result.learning_resources == []
    assert fake.prompts == []


def test_secret_in_question_is_redacted_in_pipeline_result(small_env) -> None:
    secret = "ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    pipeline, fake = make_pipeline(small_env)

    result = pipeline.run(
        f"Explain Docker containers with token {secret}",
        strategy="bm25",
    )

    assert secret not in result.question
    assert "[redacted]" in result.question
    assert secret not in fake.prompts[0]


# -- evaluation CLI errors ---------------------------------------------------


def test_evaluation_clis_fail_cleanly_when_chunks_are_missing(
    tmp_path: Path,
    capsys,
) -> None:
    from src.evaluation import answer_evaluation, evaluate, performance

    missing = str(tmp_path / "missing_chunks.jsonl")

    assert evaluate.main(["--embeddings", "mock", "--chunks", missing]) == 1
    assert "Evaluation failed" in capsys.readouterr().err

    assert performance.main(["--mode", "mock", "--chunks", missing]) == 1
    assert "Performance measurement failed" in capsys.readouterr().err

    assert answer_evaluation.main(["--mode", "mock", "--chunks", missing]) == 1
    assert "Answer evaluation failed" in capsys.readouterr().err


def test_answer_evaluation_cli_reports_generation_error_without_traceback(
    capsys,
    monkeypatch,
) -> None:
    from src.evaluation import answer_evaluation
    from src.generation.answer_generator import GenerationError

    secret = "AIzaSyA1234567890abcdefghijklmnop"

    def fail_run(self, *args, **kwargs):
        raise GenerationError(f"provider error with key={secret}")

    monkeypatch.setattr(answer_evaluation.CloudOpsPipeline, "run", fail_run)
    code = answer_evaluation.main(["--mode", "mock", "--limit", "1"])
    err = capsys.readouterr().err

    assert code == 1
    assert "Answer evaluation failed" in err
    assert secret not in err
    assert "[redacted]" in err
    assert "Traceback" not in err
