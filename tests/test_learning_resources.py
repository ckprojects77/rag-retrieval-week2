"""Day 5 learning resource recommendation tests (offline)."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from src.recommendations.learning_resources import (
    LearningResourceRecommender,
    recommend_resources,
)
from src.recommendations.resource_catalogue import (
    ALLOWED_RESOURCE_DOMAINS,
    LEARNING_LEVELS,
    RESOURCE_CATALOGUE,
    TOPIC_LABELS,
    ResourceCatalogueEntry,
    catalogue_snapshot,
    validate_resource_url,
)
from src.retrievers.query import process_query
from tests.day5_helpers import make_hit


def test_catalogue_urls_are_verified_official_https_links() -> None:
    assert RESOURCE_CATALOGUE
    for entry in RESOURCE_CATALOGUE:
        parsed = urlsplit(entry.url)
        assert parsed.scheme == "https"
        assert parsed.hostname in ALLOWED_RESOURCE_DOMAINS
        assert parsed.username is None and parsed.password is None
        assert entry.level in LEARNING_LEVELS
        assert entry.technology == TOPIC_LABELS[entry.topic]
        assert entry.name.strip()
        assert entry.description.strip()


def test_catalogue_covers_every_knowledge_base_topic_with_a_beginner_entry() -> None:
    expected = {
        "cloud",
        "aws",
        "azure",
        "google_cloud",
        "linux",
        "networking",
        "docker",
        "kubernetes",
        "git",
        "jenkins",
        "cicd",
        "terraform",
        "monitoring",
        "security",
    }
    assert set(TOPIC_LABELS) == expected
    for topic in expected:
        levels = {entry.level for entry in RESOURCE_CATALOGUE if entry.topic == topic}
        assert "Beginner" in levels, topic
        assert any(entry.topic == topic for entry in RESOURCE_CATALOGUE)


def test_catalogue_snapshot_is_json_friendly() -> None:
    snapshot = catalogue_snapshot()
    assert len(snapshot) == len(RESOURCE_CATALOGUE)
    assert set(snapshot[0]) == {"topic", "name", "technology", "level", "url", "description"}


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "http://docs.docker.com/get-started/",
        "ftp://kubernetes.io/docs/",
        "https://user:pass@docs.docker.com/get-started/",
        "https://docs.docker.com:8443/get-started/",
        "https://evil.example.com/docker",
        "https://docs.docker.com/\nInjected",
        None,
        42,
    ],
)
def test_validate_resource_url_rejects_unsafe_urls(url) -> None:
    with pytest.raises(ValueError):
        validate_resource_url(url)


def test_validate_resource_url_accepts_catalogue_urls() -> None:
    for entry in RESOURCE_CATALOGUE:
        assert validate_resource_url(entry.url) == entry.url
        assert validate_resource_url(f"  {entry.url}  ") == entry.url


def test_catalogue_rejects_bad_entries() -> None:
    with pytest.raises(ValueError, match="topic"):
        ResourceCatalogueEntry("unknown", "Name", "Technology", "Beginner", "https://docs.docker.com/", "Description")
    with pytest.raises(ValueError, match="level"):
        ResourceCatalogueEntry("docker", "Name", "Docker", "Expert", "https://docs.docker.com/", "Description")
    with pytest.raises(ValueError, match="name"):
        ResourceCatalogueEntry("docker", " ", "Docker", "Beginner", "https://docs.docker.com/", "Description")
    with pytest.raises(ValueError):
        ResourceCatalogueEntry("docker", "Name", "Docker", "Beginner", "http://docs.docker.com/", "Description")


def test_docker_recommendations_include_required_fields() -> None:
    resources = recommend_resources("What is Docker?")

    assert 1 <= len(resources) <= 5
    assert all(resource.technology == "Docker" for resource in resources)
    for resource in resources:
        assert resource.name
        assert resource.level in LEARNING_LEVELS
        assert resource.url.startswith("https://")
        assert resource.description
    assert resources[0].level == "Beginner"
    urls = {entry.url for entry in RESOURCE_CATALOGUE}
    assert all(resource.url in urls for resource in resources)


@pytest.mark.parametrize(
    ("question", "expected_technology"),
    [
        ("What is cloud computing?", "Cloud Computing"),
        ("Explain AWS EC2 and S3", "AWS"),
        ("How do Azure virtual machines work?", "Azure"),
        ("What is Google Cloud Compute Engine?", "Google Cloud"),
        ("Explain Linux file permissions", "Linux"),
        ("How does DNS work?", "Networking"),
        ("Explain Docker images", "Docker"),
        ("What is a Kubernetes pod?", "Kubernetes"),
        ("How do Git branches work?", "Git and GitHub"),
        ("What is a Jenkins pipeline?", "Jenkins"),
        ("Explain CI/CD pipelines", "CI/CD"),
        ("How does Terraform plan work?", "Terraform"),
        ("Explain Prometheus monitoring", "Monitoring"),
        ("What is least privilege security?", "Security"),
    ],
)
def test_each_supported_topic_gets_relevant_resources(
    question: str,
    expected_technology: str,
) -> None:
    resources = recommend_resources(question)

    assert resources
    assert resources[0].technology == expected_technology
    assert all(resource.url in {entry.url for entry in RESOURCE_CATALOGUE} for resource in resources)


def test_unknown_topic_returns_no_resources() -> None:
    assert recommend_resources("How do I bake sourdough bread at home?") == []
    with pytest.raises(ValueError):
        recommend_resources("")


def test_limit_controls_number_of_resources() -> None:
    two = recommend_resources("Explain Docker", limit=2)
    assert len(two) == 2
    one = recommend_resources("Explain Azure virtual machines and Docker", limit=3)
    assert len(one) == 3
    with pytest.raises(ValueError, match="limit"):
        recommend_resources("Explain Docker", limit=0)
    with pytest.raises(ValueError, match="limit"):
        recommend_resources("Explain Docker", limit=21)
    with pytest.raises(ValueError, match="limit"):
        recommend_resources("Explain Docker", limit=True)


def test_recommender_validates_default_limit() -> None:
    with pytest.raises(ValueError):
        LearningResourceRecommender(max_resources=0)


def test_topics_can_come_from_retrieved_hits() -> None:
    hit = make_hit(
        "docker::0000",
        "Docker containers run images and use volumes.",
        source="docker.md",
    )
    resources = recommend_resources(hits=[hit])
    assert resources
    assert resources[0].technology == "Docker"


def test_hit_mapping_is_supported() -> None:
    hits = [{"source": "terraform.md", "text": "Terraform uses state and plan."}]
    resources = recommend_resources(hits=hits)
    assert resources
    assert resources[0].technology == "Terraform"


def test_query_info_is_reused_without_reprocessing() -> None:
    info = process_query("Explain Kubernetes deployments")
    resources = recommend_resources(query_info=info)
    assert resources
    assert resources[0].technology == "Kubernetes"


def test_user_supplied_url_is_never_returned() -> None:
    question = "Explain Docker from https://evil.example.com/learn and https://docs.docker.com/"
    resources = recommend_resources(question)
    assert resources
    assert all("evil.example.com" not in resource.url for resource in resources)
    assert all(resource.url in {entry.url for entry in RESOURCE_CATALOGUE} for resource in resources)


def test_summary_prioritizes_specific_technology_before_general_cloud() -> None:
    resources = recommend_resources("Explain AWS EC2 in the cloud", limit=4)
    assert len(resources) == 4
    assert resources[0].technology == "AWS"
    assert any(resource.technology == "Cloud Computing" for resource in resources)


def test_learning_resource_as_dict() -> None:
    resource = recommend_resources("Explain Docker", limit=1)[0]
    data = resource.as_dict()
    assert set(data) == {"name", "technology", "level", "url", "description", "topic"}
    assert data["url"] == resource.url


def test_invalid_hits_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="hits"):
        recommend_resources("Explain Docker", hits="docker.md")
