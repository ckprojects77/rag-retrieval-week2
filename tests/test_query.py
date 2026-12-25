"""Offline tests for query validation, normalization and classification."""

from __future__ import annotations

import pytest

from src.retrievers import (
    DOMAINS,
    TECHNOLOGIES,
    QueryInfo,
    QueryProcessor,
    extract_search_terms,
    normalize_query,
    process_query,
)
from src.retrievers.keyword import tokenize

SECRET = "AIzaSyVerySecretKey1234567890"


def test_normalization_collapses_whitespace_without_rewriting() -> None:
    raw = "  How   does\tDocker work?\n"

    info = process_query(raw)

    assert isinstance(info, QueryInfo)
    assert info.normalized == "How does Docker work?"
    assert info.original == raw
    assert list(info.tokens) == tokenize(info.normalized)
    assert info.tokens == ("how", "does", "docker", "work")


def test_zero_width_and_control_characters_are_removed_safely() -> None:
    assert normalize_query("docker\u200b run") == "docker run"
    assert normalize_query("docker\x00run") == "docker run"
    assert normalize_query("\ufeffLinux  commands") == "Linux commands"


@pytest.mark.parametrize(
    "query",
    ["", "   ", "???", None, 123, b"docker", ["docker"], "a" * 1001],
)
def test_invalid_queries_are_rejected(query) -> None:
    with pytest.raises(ValueError):
        process_query(query)  # type: ignore[arg-type]


def test_over_long_query_error_does_not_echo_a_secret() -> None:
    query = f"{SECRET} " + "docker " * 300

    with pytest.raises(ValueError) as info:
        process_query(query)

    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How does Docker build an image?", ("docker",)),
        ("kubectl get pods -A", ("kubernetes",)),
        ("What is AWS EC2?", ("aws",)),
        ("Azure virtual machines", ("azure",)),
        ("Google Cloud Storage buckets", ("google_cloud",)),
        ("chmod 644 file.txt", ("linux",)),
        ("terraform plan", ("terraform",)),
        ("git rebase main", ("git",)),
        ("Jenkins pipeline", ("jenkins",)),
        ("DOCKER and K8S", ("docker", "kubernetes")),
        (
            "Compare Docker and Kubernetes on AWS",
            ("docker", "kubernetes", "aws"),
        ),
    ],
)
def test_technology_identification(query: str, expected: tuple[str, ...]) -> None:
    info = process_query(query)

    assert info.technologies == expected
    assert set(info.technologies) <= set(TECHNOLOGIES)


def test_technology_patterns_use_word_boundaries_and_ignore_case() -> None:
    info = process_query("The flaws in the law do not mention cloud basics.")

    assert info.technologies == ()
    assert process_query("DOCKER images").technologies == ("docker",)


@pytest.mark.parametrize(
    ("query", "expected_domain"),
    [
        ("Docker containers and images", "containers"),
        ("Docker containers and images", "devops"),
        ("Amazon S3 bucket in a region", "cloud"),
        ("terraform apply", "infrastructure_as_code"),
        ("git merge and pull request", "version_control"),
        ("Prometheus alerts and logs", "monitoring"),
        ("DNS and subnet routing", "networking"),
        ("encryption and IAM secrets", "security"),
        ("chmod 644 file", "linux"),
        ("CI/CD pipeline with GitHub Actions", "ci_cd"),
    ],
)
def test_domain_identification(query: str, expected_domain: str) -> None:
    info = process_query(query)

    assert expected_domain in info.domains
    assert set(info.domains) <= set(DOMAINS)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is Docker?", "definition"),
        ("What does Kubernetes do?", "definition"),
        ("Define a pod", "definition"),
        ("Explain how Terraform works", "definition"),
        ("How do I run a Docker container?", "how_to"),
        ("How does Linux memory work?", "how_to"),
        ("Differentiate Docker vs Kubernetes", "comparison"),
        ("What is the difference between EC2 and S3?", "comparison"),
        ("Compare Docker and Kubernetes", "comparison"),
        ("Why is my pod failing with an error?", "troubleshooting"),
        ("How to fix a failed deployment", "troubleshooting"),
        ("The build is broken, help debug it", "troubleshooting"),
        ("Which command lists Kubernetes pods?", "command"),
        ("kubectl get pods", "command"),
        ("Tell me about Linux permissions", "general"),
    ],
)
def test_query_classification(query: str, expected: str) -> None:
    assert process_query(query).query_type == expected


def test_search_terms_remove_stopwords_and_keep_order() -> None:
    info = process_query("What is the Docker container for the images?")

    assert info.tokens == (
        "what",
        "is",
        "the",
        "docker",
        "container",
        "for",
        "the",
        "images",
    )
    assert info.search_terms == ("docker", "container", "images")


def test_search_terms_are_unique_and_keep_digits_and_flags() -> None:
    assert extract_search_terms("docker docker images on t3.micro 644") == (
        "docker",
        "images",
        "t3",
        "micro",
        "644",
    )
    assert extract_search_terms("What is it?") == ("what", "is", "it")


def test_query_processor_wrapper_and_determinism() -> None:
    processor = QueryProcessor()

    first = processor.process("How does Docker work on AWS?")
    second = process_query("How does Docker work on AWS?")

    assert first == second
    assert first.as_dict()["query"] == "How does Docker work on AWS?"
    assert first.as_dict()["technologies"] == ["docker", "aws"]


def test_secret_is_redacted_from_safe_log_and_as_dict() -> None:
    info = process_query(f"my key {SECRET} for docker")

    assert info.has_secret is True
    assert SECRET not in info.safe_for_log
    assert "[redacted]" in info.safe_for_log
    assert SECRET not in str(info.as_dict())
    assert info.as_dict()["tokens"] == []
    assert info.as_dict()["search_terms"] == []


def test_safe_log_is_length_bounded_for_normal_queries() -> None:
    info = process_query("docker " * 100)

    assert info.has_secret is False
    assert len(info.safe_for_log) <= 200
    assert info.safe_for_log.endswith("...")
