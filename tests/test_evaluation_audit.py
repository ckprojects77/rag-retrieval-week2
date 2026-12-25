"""Day 6 audit tests for evaluation metrics, datasets, answer checks and benchmarks.

Every test is offline. Mock embeddings are labelled as mock. No test claims
mock results as real Gemini quality.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.answer_evaluation import (
    RUBRIC_CRITERIA,
    content_words,
    evaluate_answer,
    load_answer_dataset,
    run_answer_evaluation,
    split_claim_sentences,
    summarize_manual_review,
)
from src.evaluation.evaluate import (
    DeterministicHashEmbeddings,
    build_manager,
    chunk_source_map,
    create_evaluation_embeddings,
    format_summary as format_retrieval_summary,
    load_chunks,
    load_dataset,
    run_retrieval_evaluation,
    validate_dataset,
)
from src.evaluation.metrics import (
    aggregate_strategy,
    evaluate_strategy_metrics,
    hit_at_k,
    latency_stats,
    percentile,
    precision_at_k,
    reciprocal_rank,
    recall_at_k,
    relevant_in_top_k,
    score_question,
)
from src.evaluation.performance import (
    STAGES,
    BenchmarkLLM,
    create_generation_backend,
    create_pipeline,
    run_performance_measurement,
)
from src.generation.answer_generator import (
    INSUFFICIENT_MESSAGE,
    AnswerCitation,
    AnswerGenerator,
    GeneratedAnswer,
)
from src.generation.context_builder import build_context
from src.generation.pipeline import CloudOpsPipeline
from src.generation.token_manager import TokenManager
from src.retrievers.manager import RETRIEVAL_STRATEGIES
from tests.day5_helpers import make_bundle, make_hit, make_result
from tests.retriever_helpers import COLLECTION, build_temp_index, topic_records
from tests.stage2_fakes import FakeLLM, HashEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "output" / "chunks.jsonl"
QUESTIONS_PATH = PROJECT_ROOT / "src" / "evaluation" / "test_questions.json"

GOOD_REPLY = (
    "## Answer\n\n"
    "Docker containers run Docker images [1]. A Dockerfile builds an image [1].\n\n"
    "## Key points\n\n"
    "- Docker containers run images [1].\n"
)


# -- retrieval metric mathematics -------------------------------------------


def test_precision_recall_hit_and_mrr_exact_values() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = ["b", "d", "z"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert hit_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)

    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)
    assert hit_at_k(retrieved, relevant, 4) == 1.0
    assert relevant_in_top_k(retrieved, relevant, 4) == ["b", "d"]


def test_missing_results_count_as_not_relevant_for_precision() -> None:
    assert precision_at_k(["a"], ["a", "b"], 4) == pytest.approx(0.25)
    assert recall_at_k(["a"], ["a", "b"], 4) == pytest.approx(0.5)
    assert hit_at_k(["a"], ["a", "b"], 4) == 1.0
    assert precision_at_k([], ["a"], 4) == 0.0
    assert recall_at_k([], ["a"], 4) == 0.0
    assert hit_at_k([], ["a"], 4) == 0.0
    assert reciprocal_rank([], ["a"]) == 0.0


def test_no_relevant_result_gives_zero_scores() -> None:
    assert reciprocal_rank(["a", "b"], ["c"]) == 0.0
    assert hit_at_k(["a", "b"], ["c"], 4) == 0.0
    assert recursive_zero(["a"], ["c"])


def recursive_zero(retrieved: list[str], relevant: list[str]) -> bool:
    return precision_at_k(retrieved, relevant, 1) == 0.0


def test_duplicate_retrieved_ids_are_ignored_after_first_appearance() -> None:
    assert precision_at_k(["a", "a", "b"], ["b"], 2) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "a", "b"], ["b"]) == pytest.approx(0.5)
    assert relevant_in_top_k(["a", "a", "b"], ["b"], 3) == ["b"]


@pytest.mark.parametrize("k", [0, -1, True, "3", 2.5, None])
def test_invalid_k_is_rejected(k) -> None:
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], k)


def test_invalid_ids_are_rejected() -> None:
    with pytest.raises(ValueError):
        precision_at_k("abc", ["a"], 1)
    with pytest.raises(ValueError):
        precision_at_k(["", "a"], ["a"], 1)
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], 123)  # type: ignore[arg-type]


def test_percentile_uses_nearest_rank_without_interpolation() -> None:
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    assert percentile(values, 95) == 100
    assert percentile(values, 90) == 90
    assert percentile(values, 50) == 50
    assert percentile(values, 0) == 10
    assert percentile([], 95) == 0.0
    with pytest.raises(ValueError):
        percentile(values, 101)
    with pytest.raises(ValueError):
        percentile(values, "95")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        percentile([float("nan")], 95)


def test_latency_stats_exact_values() -> None:
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 100.0])

    assert stats["count"] == 5.0
    assert stats["mean_ms"] == pytest.approx(22.0)
    assert stats["median_ms"] == pytest.approx(3.0)
    assert stats["p95_ms"] == pytest.approx(100.0)
    assert stats["min_ms"] == pytest.approx(1.0)
    assert stats["max_ms"] == pytest.approx(100.0)
    assert latency_stats([])["count"] == 0.0
    with pytest.raises(ValueError):
        latency_stats([-1.0])
    with pytest.raises(ValueError):
        latency_stats([float("inf")])


def test_questions_with_no_relevant_set_are_handled_consistently() -> None:
    row = {
        "retrieved_ids": ["a", "b"],
        "relevant_ids": [],
        "top_k": 2,
        "latency_ms": 5.0,
    }
    scored = score_question(row)

    assert scored["judged"] is False
    assert scored["precision_at_k"] == 0.0
    assert scored["recall_at_k"] == 0.0
    assert scored["hit_rate_at_k"] == 0.0
    assert scored["mrr"] == 0.0


def test_aggregate_excludes_unjudged_rows_from_metric_means() -> None:
    rows = [
        {
            "strategy": "bm25",
            "retrieved_ids": ["a", "b"],
            "relevant_ids": ["b"],
            "top_k": 2,
            "latency_ms": 10.0,
        },
        {
            "strategy": "bm25",
            "retrieved_ids": ["c"],
            "relevant_ids": [],
            "top_k": 2,
            "latency_ms": 20.0,
        },
    ]
    metrics = evaluate_strategy_metrics(rows)
    result = metrics["bm25"]

    assert result.question_count == 2
    assert result.evaluated_questions == 1
    assert result.unjudged_questions == 1
    assert result.precision_at_k == pytest.approx(0.5)
    assert result.recall_at_k == pytest.approx(1.0)
    assert result.hit_rate_at_k == pytest.approx(1.0)
    assert result.mrr == pytest.approx(0.5)
    assert result.latency_ms["count"] == 2.0
    assert result.latency_ms["mean_ms"] == pytest.approx(15.0)

    empty = aggregate_strategy("semantic", [])
    assert empty.question_count == 0
    assert empty.evaluated_questions == 0

    only_unjudged = aggregate_strategy(
        "semantic",
        [
            {
                "retrieved_ids": ["a"],
                "relevant_ids": [],
                "top_k": 1,
                "latency_ms": 1.0,
            }
        ],
    )
    assert only_unjudged.unjudged_questions == 1
    assert only_unjudged.precision_at_k == 0.0


# -- dataset validation ------------------------------------------------------


def _small_chunks() -> list[dict[str, str]]:
    return [
        {
            "chunk_id": "docker::0000",
            "source": "docker.md",
            "text": "Docker containers run Docker images.",
        },
        {
            "chunk_id": "aws_ec2::0000",
            "source": "aws_services.md",
            "text": "Amazon AWS EC2 gives virtual servers.",
        },
    ]


def _small_dataset() -> dict:
    return {
        "version": "test",
        "topics": ["Docker", "AWS"],
        "corpus": {"chunk_count": 2, "source_count": 2},
        "questions": [
            {
                "id": "T1",
                "topic": "Docker",
                "category": "devops",
                "question": "Explain Docker containers",
                "expected_sources": ["docker.md"],
                "expected_chunk_ids": ["docker::0000"],
            },
            {
                "id": "T2",
                "topic": "AWS",
                "category": "cloud",
                "question": "Explain AWS EC2",
                "expected_sources": ["aws_services.md"],
                "expected_chunk_ids": ["aws_ec2::0000"],
            },
        ],
    }


def test_small_dataset_validates_against_small_chunks() -> None:
    summary = validate_dataset(_small_dataset(), _small_chunks())

    assert summary["question_count"] == 2
    assert summary["topic_count"] == 2
    assert summary["chunk_count"] == 2
    assert summary["source_count"] == 2
    assert summary["distinct_labelled_chunks"] == 2


def test_dataset_rejects_unknown_chunk_id() -> None:
    dataset = _small_dataset()
    dataset["questions"][0]["expected_chunk_ids"] = ["missing::9999"]
    with pytest.raises(ValueError, match="not in the chunks file"):
        validate_dataset(dataset, _small_chunks())


def test_dataset_rejects_chunk_from_unlisted_source() -> None:
    dataset = _small_dataset()
    dataset["questions"][0]["expected_chunk_ids"] = ["aws_ec2::0000"]
    with pytest.raises(ValueError, match="that source is not"):
        validate_dataset(dataset, _small_chunks())


def test_dataset_rejects_duplicate_question_id() -> None:
    dataset = _small_dataset()
    dataset["questions"][1]["id"] = "T1"
    with pytest.raises(ValueError, match="Duplicate question id"):
        validate_dataset(dataset, _small_chunks())


def test_dataset_rejects_uncovered_topic_and_bad_category() -> None:
    dataset = _small_dataset()
    dataset["questions"] = [dataset["questions"][0]]
    dataset["corpus"] = {}
    with pytest.raises(ValueError, match="does not cover every declared topic"):
        validate_dataset(dataset, _small_chunks())

    dataset = _small_dataset()
    dataset["questions"][0]["category"] = "other"
    with pytest.raises(ValueError, match="invalid category"):
        validate_dataset(dataset, _small_chunks())


def test_dataset_rejects_corpus_count_mismatch() -> None:
    dataset = _small_dataset()
    dataset["corpus"]["chunk_count"] = 99
    with pytest.raises(ValueError, match="chunks file has 2"):
        validate_dataset(dataset, _small_chunks())


def test_loaders_reject_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        load_answer_dataset(tmp_path / "missing.json")


@pytest.mark.skipif(
    not (CHUNKS_PATH.exists() and QUESTIONS_PATH.exists()),
    reason="knowledge-base chunks file is not present",
)
def test_real_dataset_uses_actual_chunk_ids_and_covers_all_topics() -> None:
    dataset = load_dataset(QUESTIONS_PATH)
    chunks = load_chunks(CHUNKS_PATH)
    summary = validate_dataset(dataset, chunks, chunks_path=CHUNKS_PATH)

    assert summary["question_count"] == 38
    assert summary["topic_count"] == 15
    assert summary["chunk_count"] == 95
    assert summary["source_count"] == 14

    sources = chunk_source_map(chunks)
    by_id = {record["chunk_id"]: record for record in chunks}
    seen_topics: set[str] = set()
    for question in dataset["questions"]:
        seen_topics.add(question["topic"])
        expected_ids = question["expected_chunk_ids"]
        assert expected_ids
        for chunk_id in expected_ids:
            assert chunk_id in by_id, question["id"]
            assert sources[chunk_id] in question["expected_sources"]
            assert by_id[chunk_id]["text"].strip()
        combined = " ".join(by_id[chunk_id]["text"] for chunk_id in expected_ids)
        shared = content_words(question["question"]) & content_words(combined)
        assert shared, f"{question['id']} has no content-word link to its chunks"
    assert len(seen_topics) == 15


# -- mock embeddings and retrieval evaluation report -------------------------


def test_mock_embeddings_are_deterministic_normalized_and_labelled_not_real() -> None:
    embeddings = DeterministicHashEmbeddings(dimension=64)
    first = embeddings.embed_query("Explain Docker")
    second = embeddings.embed_query("Explain Docker")
    other = embeddings.embed_query("Explain Kubernetes")

    assert embeddings.query_calls == 3
    assert first == second
    assert first != other
    assert len(first) == 64
    assert sum(value * value for value in first) == pytest.approx(1.0)

    documents = embeddings.embed_documents(["Docker", "Kubernetes"])
    assert embeddings.document_calls == 1
    assert len(documents) == 2

    _, description = create_evaluation_embeddings("mock")
    assert description.startswith("mock:")
    assert "not Gemini" in description
    with pytest.raises(ValueError):
        create_evaluation_embeddings("other")
    with pytest.raises(ValueError):
        DeterministicHashEmbeddings(dimension=4)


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


def test_retrieval_evaluation_covers_all_six_strategies(small_env) -> None:
    questions = [
        {
            "id": "T1",
            "topic": "Docker",
            "category": "devops",
            "question": "Explain Docker containers and images",
            "expected_chunk_ids": ["docker::0000"],
        },
        {
            "id": "T2",
            "topic": "AWS",
            "category": "cloud",
            "question": "Explain Amazon AWS EC2 instances",
            "expected_chunk_ids": ["aws_ec2::0000"],
        },
    ]
    manager = build_manager(
        small_env.embeddings,
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
    )
    report = run_retrieval_evaluation(
        manager,
        questions,
        top_k=4,
        embedding_description="test: fake HashEmbeddings (not Gemini)",
        dataset_meta={"question_count": 2},
    )

    strategy_names = [item["strategy"] for item in report["strategies"]]
    assert strategy_names == list(RETRIEVAL_STRATEGIES)
    assert len(strategy_names) == 6
    assert report["question_count"] == 2
    assert len(report["details"]) == 12
    assert report["settings"]["top_k"] == 4
    assert report["settings"]["rerank"] is False
    assert "not Gemini" in report["embeddings"]

    for item in report["strategies"]:
        assert item["question_count"] == 2
        assert item["evaluated_questions"] == 2
        assert item["unjudged_questions"] == 0
        for key in ("precision_at_k", "recall_at_k", "hit_rate_at_k", "mrr"):
            assert 0.0 <= item[key] <= 1.0
        assert item["latency_ms"]["count"] == 2.0
        assert item["latency_ms"]["mean_ms"] >= 0.0

    metadata_rows = [
        row
        for row in report["details"]
        if row["strategy"] == "metadata"
    ]
    assert metadata_rows
    assert all(row["question_id"] in {"T1", "T2"} for row in metadata_rows)
    assert {row["partial"] for row in report["details"]} <= {True, False}

    summary = format_retrieval_summary(report)
    for name in RETRIEVAL_STRATEGIES:
        assert name in summary

    with pytest.raises(ValueError):
        run_retrieval_evaluation(manager, [])
    with pytest.raises(ValueError):
        run_retrieval_evaluation(manager, questions, top_k=0)


def test_metadata_strategy_receives_category_filter_only(small_env) -> None:
    questions = [
        {
            "id": "T1",
            "topic": "Docker",
            "category": "devops",
            "question": "container",
            "expected_chunk_ids": ["docker::0000"],
        },
        {
            "id": "T2",
            "topic": "AWS",
            "category": "cloud",
            "question": "server",
            "expected_chunk_ids": ["aws_ec2::0000"],
        },
    ]
    manager = build_manager(
        small_env.embeddings,
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
    )
    report = run_retrieval_evaluation(
        manager,
        questions,
        top_k=4,
        strategies=["metadata", "bm25"],
        embedding_description="test: fake embeddings",
    )
    rows = report["details"]
    metadata_categories = {
        row["question_id"]: row["partial"] for row in rows if row["strategy"] == "metadata"
    }
    assert set(metadata_categories) == {"T1", "T2"}
    bm25_rows = [row for row in rows if row["strategy"] == "bm25"]
    assert bm25_rows
    assert all("filters" not in row for row in bm25_rows)
    assert [item["strategy"] for item in report["strategies"]] == ["metadata", "bm25"]


# -- answer quality automated checks -----------------------------------------


def test_grounded_answer_passes_automated_checks() -> None:
    bundle = make_bundle()
    generator = AnswerGenerator(llm=FakeLLM(reply=GOOD_REPLY), token_manager=TokenManager())
    answer = generator.generate(
        "Explain Docker containers",
        bundle,
        response_length="medium",
    )

    checks = evaluate_answer(
        {
            "id": "T1",
            "expect_insufficient": False,
            "expected_key_terms": ["docker", "container", "image"],
        },
        answer,
        bundle,
        response_length="medium",
    )

    assert checks["insufficient_returned"] is False
    assert checks["insufficient_correct"] is True
    assert checks["citations_valid"] is True
    assert checks["mapping_ok"] is True
    assert checks["citation_mapping_problems"] == []
    assert checks["key_term_coverage"] == 1.0
    assert checks["key_terms_ok"] is True
    assert checks["grounding_heuristic_ratio"] == 1.0
    assert checks["grounding_heuristic_ok"] is True
    assert checks["automated_pass"] is True


def test_invalid_citation_number_is_removed_and_fails_validation() -> None:
    bundle = make_bundle()
    generator = AnswerGenerator(
        llm=FakeLLM(
            reply=(
                "## Answer\n\n"
                "Docker containers run Docker images [1]. See also [99].\n"
            )
        )
    )
    answer = generator.generate("Explain Docker containers", bundle)

    assert "[99]" not in answer.text
    assert answer.invalid_citations == (99,)
    checks = evaluate_answer(
        {
            "id": "T4",
            "expect_insufficient": False,
            "expected_key_terms": ["docker"],
        },
        answer,
        bundle,
    )
    assert checks["citations_valid"] is False
    assert checks["invalid_citations"] == [99]
    assert checks["automated_pass"] is False


def test_citation_mapping_mismatch_fails_validation() -> None:
    bundle = make_bundle()
    citation = AnswerCitation(
        number=1,
        chunk_id="wrong::0000",
        source="wrong.md",
        source_path="data/devops/wrong.md",
        title="Wrong Source",
        heading_path="Wrong Source > Section",
        category="devops",
        strategy="semantic",
        score=0.9,
        cited=True,
    )
    answer = GeneratedAnswer(
        question="Explain Docker containers",
        text="Docker containers run Docker images [1].",
        main_answer="Docker containers run Docker images [1].",
        citations=[citation],
        cited_numbers=(1,),
        insufficient=False,
    )

    checks = evaluate_answer(
        {
            "id": "T1",
            "expect_insufficient": False,
            "expected_key_terms": ["docker", "container"],
        },
        answer,
        bundle,
    )

    assert checks["mapping_ok"] is False
    assert checks["citations_valid"] is False
    assert any("chunk_id" in problem for problem in checks["citation_mapping_problems"])
    assert checks["automated_pass"] is False


def test_out_of_knowledge_base_refusal_passes_automated_checks() -> None:
    bundle = make_bundle()
    refusal = GeneratedAnswer(
        question="What is the price of AWS Lambda in rupees?",
        text=INSUFFICIENT_MESSAGE,
        main_answer=INSUFFICIENT_MESSAGE,
        insufficient=True,
    )

    checks = evaluate_answer(
        {"id": "T2", "expect_insufficient": True, "expected_key_terms": []},
        refusal,
        bundle,
    )

    assert checks["insufficient_returned"] is True
    assert checks["insufficient_correct"] is True
    assert checks["insufficient_has_no_sources"] is True
    assert checks["citations_valid"] is True
    assert checks["grounding_heuristic_ratio"] is None
    assert checks["automated_pass"] is True


def test_wrong_refusal_and_guessed_answer_fail_automated_checks() -> None:
    bundle = make_bundle()
    refusal = GeneratedAnswer(
        question="Explain Docker containers",
        text=INSUFFICIENT_MESSAGE,
        main_answer=INSUFFICIENT_MESSAGE,
        insufficient=True,
    )
    wrong_refusal = evaluate_answer(
        {"id": "T3", "expect_insufficient": False, "expected_key_terms": ["docker"]},
        refusal,
        bundle,
    )
    assert wrong_refusal["insufficient_correct"] is False
    assert wrong_refusal["automated_pass"] is False

    generator = AnswerGenerator(
        llm=FakeLLM(reply="## Answer\n\nThe price is 5 rupees [1].\n")
    )
    guessed = generator.generate("What is the price?", bundle)
    guessed_checks = evaluate_answer(
        {
            "id": "T4",
            "expect_insufficient": True,
            "expected_key_terms": [],
        },
        guessed,
        bundle,
    )
    assert guessed_checks["insufficient_returned"] is False
    assert guessed_checks["insufficient_correct"] is False
    assert guessed_checks["automated_pass"] is False


def test_meta_commentary_fails_automated_answer_checks() -> None:
    bundle = make_bundle()
    segment = bundle.segments[0]
    citation = AnswerCitation(
        number=1,
        chunk_id=segment.chunk_id,
        source=segment.source,
        source_path=segment.source_path,
        title=segment.title,
        heading_path=segment.heading_path,
        category=segment.category,
        strategy=segment.strategy,
        score=segment.score,
        cited=True,
    )
    answer = GeneratedAnswer(
        question="Explain Docker containers",
        text=(
            "## Answer\n\n"
            "Docker containers run Docker images [1]. "
            "This response is limited to 450 tokens.\n"
        ),
        main_answer=(
            "Docker containers run Docker images [1]. "
            "This response is limited to 450 tokens."
        ),
        citations=[citation],
        cited_numbers=(1,),
        insufficient=False,
    )

    checks = evaluate_answer(
        {
            "id": "T1",
            "expect_insufficient": False,
            "expected_key_terms": ["docker", "image"],
        },
        answer,
        bundle,
        response_length="medium",
    )

    assert checks["meta_commentary_ok"] is False
    assert checks["meta_commentary_sentences"] == [
        "This response is limited to 450 tokens."
    ]
    assert checks["automated_pass"] is False


def test_generated_meta_sentence_is_removed_before_evaluation() -> None:
    bundle = make_bundle()
    reply = (
        "## Answer\n\n"
        "Docker containers run Docker images [1]. "
        "This response is limited to 450 tokens.\n"
    )
    generator = AnswerGenerator(llm=FakeLLM(reply=reply))
    answer = generator.generate(
        "Explain Docker containers",
        bundle,
        response_length="medium",
    )
    checks = evaluate_answer(
        {
            "id": "T1",
            "expect_insufficient": False,
            "expected_key_terms": ["docker", "image"],
        },
        answer,
        bundle,
        response_length="medium",
    )

    assert "limited to" not in answer.text
    assert checks["meta_commentary_ok"] is True
    assert checks["meta_commentary_sentences"] == []
    assert checks["automated_pass"] is True


def test_grounded_answer_checks_ignore_headings_and_code_blocks() -> None:
    text = (
        "## Heading\n"
        "Use `docker run` to start a container.\n\n"
        "```bash\ndocker ps\n```\n"
        "Second sentence. Third one!"
    )
    assert split_claim_sentences(text) == [
        "Use docker run to start a container.",
        "Second sentence.",
        "Third one!",
    ]
    words = content_words("The Docker containers are running quickly")
    assert "docker" in words
    assert "container" in words
    assert "the" not in words
    assert "are" not in words


def test_answer_dataset_has_answerable_and_out_of_kb_questions() -> None:
    dataset = load_answer_dataset()
    questions = dataset["questions"]

    assert len(questions) == 12
    assert sum(1 for item in questions if item["expect_insufficient"]) == 2
    assert sum(1 for item in questions if not item["expect_insufficient"]) == 10
    assert len({item["id"] for item in questions}) == 12
    for item in questions:
        assert item["category"] in ("cloud", "devops")
        if not item["expect_insufficient"]:
            assert item["expected_key_terms"]


def test_answer_dataset_rejects_invalid_entries(tmp_path: Path) -> None:
    dataset = {
        "questions": [
            {
                "id": "A01",
                "topic": "Docker",
                "category": "devops",
                "question": "Explain Docker",
                "expect_insufficient": False,
                "expected_key_terms": ["docker"],
            }
        ]
    }
    good = tmp_path / "good.json"
    good.write_text(json.dumps(dataset), encoding="utf-8")
    assert load_answer_dataset(good)["questions"][0]["id"] == "A01"

    duplicate = copy.deepcopy(dataset)
    duplicate["questions"].append(copy.deepcopy(dataset["questions"][0]))
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_answer_dataset(path)

    missing_terms = copy.deepcopy(dataset)
    missing_terms["questions"][0]["expected_key_terms"] = []
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(missing_terms), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_key_terms"):
        load_answer_dataset(path)

    bad_flag = copy.deepcopy(dataset)
    bad_flag["questions"][0]["expect_insufficient"] = "no"
    path = tmp_path / "flag.json"
    path.write_text(json.dumps(bad_flag), encoding="utf-8")
    with pytest.raises(ValueError, match="expect_insufficient"):
        load_answer_dataset(path)


def test_manual_review_requires_all_criteria_and_valid_scores() -> None:
    scores = {name: 4 for name in RUBRIC_CRITERIA}
    summary = summarize_manual_review(
        [
            {"id": "A01", "scores": dict(scores)},
            {"id": "A02", "scores": {**scores, "completeness": 2}},
        ]
    )

    assert summary["review_count"] == 2
    assert summary["ids"] == ["A01", "A02"]
    assert summary["factual_correctness"]["mean"] == 4.0
    assert summary["completeness"]["mean"] == 3.0
    assert summary["completeness"]["min"] == 2
    assert summary["completeness"]["max"] == 4
    assert 1.0 <= summary["overall_mean"] <= 5.0

    incomplete = dict(scores)
    incomplete.pop("relevance")
    with pytest.raises(ValueError, match="relevance"):
        summarize_manual_review([{"id": "A01", "scores": incomplete}])
    with pytest.raises(ValueError):
        summarize_manual_review(
            [{"id": "A01", "scores": {**scores, "relevance": 6}}]
        )
    with pytest.raises(ValueError):
        summarize_manual_review(
            [{"id": "A01", "scores": {**scores, "relevance": True}}]
        )
    with pytest.raises(ValueError):
        summarize_manual_review([])


class _QuestionAwareLLM:
    """Fake model that refuses a pricing question and grounds Docker answers."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, prompt: str):
        from langchain_core.messages import AIMessage

        self.calls += 1
        if "indian rupees" in prompt.lower():
            return AIMessage(content=INSUFFICIENT_MESSAGE)
        return AIMessage(
            content=(
                "## Answer\n\n"
                "Docker containers run Docker images [1]. "
                "Use docker run to start a container [1].\n"
            )
        )


def test_answer_evaluation_runs_answerable_and_out_of_kb_questions(small_env) -> None:
    llm = _QuestionAwareLLM()
    pipeline = CloudOpsPipeline(
        embeddings=small_env.embeddings,
        llm=llm,
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
        check_index_metadata=False,
    )
    specs = [
        {
            "id": "A1",
            "topic": "Docker",
            "category": "devops",
            "question": "Explain Docker containers",
            "expect_insufficient": False,
            "expected_key_terms": ["docker", "container", "image"],
        },
        {
            "id": "A2",
            "topic": "AWS",
            "category": "cloud",
            "question": "What is the current price of AWS Lambda in Indian rupees?",
            "expect_insufficient": True,
            "expected_key_terms": [],
        },
    ]

    report = run_answer_evaluation(
        pipeline,
        specs,
        strategy="bm25",
        top_k=4,
        response_length="medium",
    )

    assert report["question_count"] == 2
    assert report["strategy"] == "bm25"
    assert report["answerable_count"] == 1
    assert report["out_of_kb_count"] == 1
    assert report["out_of_kb_insufficient_count"] == 1
    assert report["automated_pass_count"] == 2
    assert report["automated_fail_count"] == 0
    results = {item["id"]: item for item in report["results"]}
    assert results["A1"]["answer_text"]
    assert results["A1"]["context"]
    assert results["A1"]["checks"]["automated_pass"] is True
    assert results["A2"]["insufficient"] is True
    assert results["A2"]["answer_text"] == INSUFFICIENT_MESSAGE
    assert results["A2"]["checks"]["automated_pass"] is True


def test_answer_evaluation_rejects_empty_questions(small_env) -> None:
    pipeline = CloudOpsPipeline(
        embeddings=small_env.embeddings,
        llm=_QuestionAwareLLM(),
        chunks_path=small_env.chunks_path,
        index_dir=small_env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=small_env.vectorstore_dir,
        check_index_metadata=False,
    )
    with pytest.raises(ValueError):
        run_answer_evaluation(pipeline, [])


# -- performance measurement -------------------------------------------------


def _performance_pipeline(env, *, llm=None) -> CloudOpsPipeline:
    return CloudOpsPipeline(
        embeddings=env.embeddings,
        llm=llm or BenchmarkLLM(),
        chunks_path=env.chunks_path,
        index_dir=env.index_dir,
        collection_name=COLLECTION,
        vectorstore_dir=env.vectorstore_dir,
        check_index_metadata=False,
    )


def test_performance_measurement_covers_all_six_strategies(small_env) -> None:
    pipeline = _performance_pipeline(small_env)
    questions = [
        {"id": "T1", "question": "Explain Docker containers", "category": "devops"},
        {"id": "T2", "question": "Explain Amazon AWS EC2", "category": "cloud"},
    ]

    report = run_performance_measurement(
        pipeline,
        questions,
        response_length="medium",
        warmup=True,
    )

    assert report["question_count"] == 2
    assert report["warmup_runs"] == 1
    assert len(report["runs"]) == 12
    strategies = [item["strategy"] for item in report["strategies"]]
    assert strategies == list(RETRIEVAL_STRATEGIES)
    for item in report["strategies"]:
        assert item["runs"] == 2
        assert set(item["stages_ms"]) == set(STAGES)
        for stage in STAGES:
            assert item["stages_ms"][stage]["count"] == 2.0
            assert item["stages_ms"][stage]["mean_ms"] >= 0.0
        assert item["mean_context_tokens"] >= 0.0


def test_performance_measurement_validates_mode_and_length(small_env) -> None:
    pipeline = _performance_pipeline(small_env)
    questions = [
        {"id": "T1", "question": "Explain Docker containers", "category": "devops"}
    ]

    with pytest.raises(ValueError):
        run_performance_measurement(pipeline, questions, response_length="huge")
    with pytest.raises(ValueError):
        run_performance_measurement(pipeline, questions, response_length="custom")
    with pytest.raises(ValueError):
        run_performance_measurement(
            pipeline,
            questions,
            response_length="custom",
            custom_tokens=10,
        )
    with pytest.raises(ValueError):
        run_performance_measurement(pipeline, [])
    with pytest.raises(ValueError):
        create_generation_backend("fake")
    with pytest.raises(ValueError):
        create_pipeline("bogus")
    assert create_generation_backend("mock")[0] == "mock"
    assert create_generation_backend("real-generation")[0] == "real"


def test_mmr_numpy_selection_matches_pure_python_fallback(tmp_path: Path, monkeypatch) -> None:
    import src.retrievers.mmr as mmr_module
    from src.retrievers.mmr import MMRRetriever

    if mmr_module._np is None:  # pragma: no cover - numpy is a project requirement
        pytest.skip("numpy is not installed")

    retriever = MMRRetriever(embeddings=None, index_dir=tmp_path)
    candidates = [
        make_hit("d1", score=0.8),
        make_hit("d2", score=0.78),
        make_hit("k8s", score=0.6),
        make_hit("linux", score=0.1),
        make_hit("aws", score=0.4),
    ]
    vectors = [
        (0.8, 0.6, 0.0),
        (0.78, 0.6258, 0.0),
        (0.6, -0.8, 0.0),
        (0.0, 0.0, 1.0),
        (0.4, 0.4, 0.8246),
    ]

    for lam in (0.0, 0.3, 0.7, 1.0):
        numpy_result = retriever._select_positions(
            candidates, vectors, limit=4, lam=lam
        )
        with monkeypatch.context() as patch:
            patch.setattr(mmr_module, "_np", None)
            fallback_result = retriever._select_positions(
                candidates, vectors, limit=4, lam=lam
            )
        assert [item[0] for item in numpy_result] == [
            item[0] for item in fallback_result
        ]
        assert [item[1] for item in numpy_result] == pytest.approx(
            [item[1] for item in fallback_result], abs=1e-9
        )
        assert [item[2] for item in numpy_result] == pytest.approx(
            [item[2] for item in fallback_result], abs=1e-9
        )


def test_mmr_orthogonal_vectors_have_exact_zero_similarity(tmp_path: Path) -> None:
    from src.retrievers.mmr import MMRRetriever

    retriever = MMRRetriever(embeddings=None, index_dir=tmp_path)
    candidates = [
        make_hit("d1", score=0.8),
        make_hit("d2", score=0.7),
        make_hit("k8s", score=0.5),
    ]
    vectors = [(1.0, 0.0), (0.0, 1.0), (1.0, 0.0)]

    selected = retriever._select_positions(candidates, vectors, limit=3, lam=0.0)

    assert [item[0] for item in selected] == [0, 1, 2]
    assert selected[0][2] == 0.0
    assert selected[1][2] == 0.0
    assert selected[2][2] == pytest.approx(1.0)


# -- saved evidence and README consistency -----------------------------------


def _saved_report(name: str) -> dict:
    return json.loads(
        (PROJECT_ROOT / "evaluation_results" / name).read_text(encoding="utf-8")
    )


def test_saved_answer_reports_keep_real_and_mock_separate() -> None:
    real = _saved_report("answers_real.json")
    mock = _saved_report("answers_mock.json")

    assert real["mode"] == "real"
    assert real["embeddings"].startswith("real:")
    assert real["generation"].startswith("real:")
    assert mock["mode"] == "mock"
    assert mock["embeddings"].startswith("mock:")
    assert mock["generation"].startswith("mock:")
    assert mock["automated_pass_count"] == 0

    refused = [
        item for item in real["results"] if item["checks"]["expect_insufficient"]
    ]
    assert len(refused) == 2
    for item in refused:
        assert item["insufficient"] is True
        assert item["answer_text"] == INSUFFICIENT_MESSAGE
        assert item["citations"] == []
        assert item["checks"]["insufficient_has_no_sources"] is True
        assert item["automated_pass"] is True
    answerable = [
        item for item in real["results"] if not item["checks"]["expect_insufficient"]
    ]
    assert len(answerable) == 10
    for item in answerable:
        assert item["checks"]["citations_valid"] is True
        assert item["checks"]["mapping_ok"] is True
        assert item["checks"]["meta_commentary_ok"] is True


def _mean_stage_ms(report: dict) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = {}
    for run in report["runs"]:
        strategy_bucket = buckets.setdefault(run["strategy"], {})
        for stage, value in run["timings_ms"].items():
            strategy_bucket.setdefault(stage, []).append(float(value))
    return {
        strategy: {
            stage: sum(values) / len(values)
            for stage, values in stage_bucket.items()
        }
        for strategy, stage_bucket in buckets.items()
    }


def test_readme_numbers_match_saved_evaluation_reports() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    prose = " ".join(readme.split())
    names = {
        "bm25": "BM25",
        "semantic": "Semantic",
        "topk": "Top-K",
        "metadata": "Metadata",
        "mmr": "MMR",
        "hybrid": "Hybrid",
    }

    retrieval = _saved_report("retrieval_real.json")
    for entry in retrieval["strategies"]:
        latency = entry["latency_ms"]
        row = (
            f"| {names[entry['strategy']]} | "
            f"{entry['precision_at_k']:.3f} | {entry['recall_at_k']:.3f} | "
            f"{entry['hit_rate_at_k']:.3f} | {entry['mrr']:.3f} | "
            f"{latency['mean_ms']:.2f} | {latency['median_ms']:.2f} | "
            f"{latency['p95_ms']:.2f} |"
        )
        assert row in readme, f"README retrieval row differs from JSON: {row}"

    for filename in (
        "performance_mock.json",
        "performance_real_embeddings.json",
        "performance_real_generation.json",
    ):
        report = _saved_report(filename)
        means = _mean_stage_ms(report)
        for strategy in RETRIEVAL_STRATEGIES:
            stage_means = means[strategy]
            row = f"| {names[strategy]} | " + " | ".join(
                f"{stage_means.get(stage, 0.0):.2f}"
                for stage in STAGES
            ) + " |"
            assert row in readme, f"README {filename} row differs: {row}"

    review_summary = _saved_report("answer_review_summary_real.json")["summary"]
    rubric_rows = (
        ("factual_correctness", "Factual correctness"),
        ("context_grounding", "Context grounding"),
        ("citation_correctness", "Citation correctness"),
        ("completeness", "Completeness"),
        ("relevance", "Relevance"),
        ("insufficient_information_handling", "Insufficient-information handling"),
        ("technical_explanation_quality", "Technical explanation quality"),
    )
    for key, label in rubric_rows:
        entry = review_summary[key]
        row = f"| {label} | {entry['mean']:.3f} | {entry['min']} | {entry['max']} |"
        assert row in readme, f"README rubric row differs from JSON: {row}"
    assert f"| **Overall mean** | **{review_summary['overall_mean']:.3f}** |" in readme

    answers = _saved_report("answers_real.json")
    assert (
        f"Automated checks passed {answers['automated_pass_count']}/"
        f"{answers['question_count']}" in prose
    )
    assert f"{answers['out_of_kb_count']} out-of-knowledge-base" in prose
    answerable = [
        item for item in answers["results"]
        if not item["checks"]["expect_insufficient"]
    ]
    ratios = [
        float(item["checks"]["grounding_heuristic_ratio"])
        for item in answerable
    ]
    if min(ratios) == max(ratios):
        assert (
            "Grounding heuristic ratios were 1.00 on all answerable answers"
            in prose
        )
    else:
        assert (
            f"Grounding heuristic ratios were {min(ratios):.2f}-{max(ratios):.2f} "
            "on answerable answers" in prose
        )
    coverages = {float(item["checks"]["key_term_coverage"]) for item in answerable}
    if coverages == {1.0}:
        assert "key-term coverage was 1.00 on all answerable questions" in prose

    e2e = _saved_report("e2e_matrix.json")
    assert f"{e2e['total_runs']} runs, {e2e['failure_count']} failures" in prose
    security = _saved_report("security_adversarial_real.json")
    assert len(security["cases"]) == 3
    assert "3 real Gemini calls" in prose

    mmr_report = _saved_report("mmr_benchmark.json")
    for result in mmr_report["results"]:
        summary = result["summary"]
        row = (
            f"| {result['label']} | {summary['before']['mean_ms']:.3f} | "
            f"{summary['before']['median_ms']:.3f} | "
            f"{summary['before']['p95_ms']:.3f} | "
            f"{summary['after']['mean_ms']:.3f} | "
            f"{summary['after']['median_ms']:.3f} | "
            f"{summary['after']['p95_ms']:.3f} |"
        )
        assert row in readme, f"README MMR row differs from JSON: {row}"
