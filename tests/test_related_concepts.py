"""Day 5 related concept tests (offline, knowledge-base grounded)."""

from __future__ import annotations

import pytest

from src.recommendations.related_concepts import (
    CONCEPT_RULES,
    KnowledgeBaseCorpus,
    RelatedConcept,
    clear_corpus_cache,
    find_related_concepts,
    get_default_corpus,
)
from src.retrievers.query import process_query
from tests.day5_helpers import make_hit


@pytest.fixture(autouse=True)
def _fresh_corpus_cache():
    clear_corpus_cache()
    yield
    clear_corpus_cache()


def names(concepts: list[RelatedConcept]) -> list[str]:
    return [concept.name for concept in concepts]


def test_every_curated_concept_rule_is_supported_by_the_knowledge_base() -> None:
    corpus = get_default_corpus()
    assert corpus.documents
    for topic, rules in CONCEPT_RULES.items():
        for rule in rules:
            assert corpus.supports(rule.pattern), f"{topic}: {rule.name} is not in the KB"


def test_docker_related_concepts_match_the_knowledge_base() -> None:
    concepts = find_related_concepts("Explain Docker containers")

    found = names(concepts)
    for expected in ("Containers", "Images", "Dockerfile", "Docker Compose", "Kubernetes"):
        assert expected in found
    assert len(found) == len(set(found))
    assert all(concept.topic == "docker" for concept in concepts)
    assert all(concept.evidence for concept in concepts)
    assert all(len(concept.evidence) <= 4 for concept in concepts)


def test_aws_ec2_concepts_only_include_supported_topics() -> None:
    concepts = find_related_concepts("What is AWS EC2?")
    found = " ".join(names(concepts)).lower()

    for expected in ("ami", "security group", "vpc", "instance", "key pair", "elastic ip"):
        assert expected in found
    for unsupported in ("ebs", "auto scaling", "load balanc"):
        assert unsupported not in found
    assert all(concept.topic == "aws" for concept in concepts)


def test_generic_aws_query_returns_core_services() -> None:
    found = names(find_related_concepts("What is AWS?"))
    for expected in ("Amazon EC2", "Amazon S3", "AWS IAM", "Amazon VPC", "Amazon CloudWatch"):
        assert expected in found


def test_kubernetes_related_concepts() -> None:
    found = names(find_related_concepts("How do Kubernetes pods work?"))
    for expected in ("Pods", "Deployments", "Services", "ConfigMap and Secret", "Namespaces"):
        assert expected in found
    assert "Docker" not in found


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Explain Azure virtual machines", "Azure Virtual Machines"),
        ("How does Google Cloud Compute Engine work?", "Compute Engine"),
        ("Explain Linux file permissions", "File permissions"),
        ("How does DNS resolve names?", "DNS"),
        ("How do Git branches work?", "Branches"),
        ("What is a Jenkins pipeline?", "Pipelines"),
        ("Explain CI/CD pipeline stages", "Pipeline stages"),
        ("How does Terraform state work?", "State"),
        ("Explain Prometheus monitoring alerts", "Metrics"),
        ("What is least privilege in security?", "Least privilege"),
        ("Explain regions and availability zones in cloud computing", "Regions and availability zones"),
    ],
)
def test_related_concepts_for_supported_topics(question: str, expected: str) -> None:
    found = names(find_related_concepts(question))
    assert expected in found


def test_unknown_topic_returns_no_concepts() -> None:
    assert find_related_concepts("How do I bake sourdough bread at home?") == []
    assert find_related_concepts("How do I bake sourdough bread?", hits=[]) == []


def test_only_concepts_supported_by_the_given_corpus_are_returned() -> None:
    small = KnowledgeBaseCorpus({"notes.md": "Docker runs containers built from images."})
    concepts = find_related_concepts("Explain Docker", corpus=small)

    found = names(concepts)
    assert "Containers" in found
    assert "Images" in found
    assert "Dockerfile" not in found
    assert "Kubernetes" not in found
    assert "Docker Compose" not in found
    assert all(concept.evidence == ("notes.md",) for concept in concepts)


def test_retrieved_hits_are_used_as_evidence_and_prioritized() -> None:
    hit = make_hit(
        "docker::0000",
        "A Docker volume keeps data after the container stops. Docker Compose starts several containers.",
        source="docker.md",
        heading="Docker Basics > Volumes",
    )
    concepts = find_related_concepts(
        "Explain Docker",
        hits=[hit],
        corpus=KnowledgeBaseCorpus({"docker.md": hit.text}),
    )
    found = names(concepts)
    assert found[0] in {"Volumes", "Docker Compose", "Containers"}
    assert all(concept.evidence[0] == "docker.md" for concept in concepts)
    assert "Containers" in found and "Volumes" in found


def test_hit_source_can_detect_topic_without_query_processing() -> None:
    hit = make_hit("k8s::0000", "Pods run containers.", source="kubernetes.md")
    concepts = find_related_concepts(query_info=None, hits=[hit])
    assert concepts
    assert concepts[0].topic == "kubernetes"


def test_query_info_is_accepted() -> None:
    info = process_query("Explain Docker images")
    concepts = find_related_concepts(query_info=info)
    assert "Images" in names(concepts)


def test_limit_and_validation() -> None:
    assert len(find_related_concepts("Explain Docker containers", limit=3)) == 3
    for bad in (0, -1, 31, True, "5"):
        with pytest.raises(ValueError, match="limit"):
            find_related_concepts("Explain Docker", limit=bad)
    with pytest.raises(ValueError, match="hits"):
        find_related_concepts("Explain Docker", hits="docker.md")
    with pytest.raises(ValueError):
        find_related_concepts("   ")


def test_concept_as_dict_is_serializable() -> None:
    import json

    concept = find_related_concepts("Explain Docker", limit=1)[0]
    data = concept.as_dict()
    json.dumps(data)
    assert set(data) == {"name", "topic", "technology", "evidence", "description"}
    assert isinstance(data["evidence"], list)


def test_missing_corpus_still_uses_retrieved_hits_only() -> None:
    hit = make_hit("docker::0000", "Docker containers run images.", source="docker.md")
    concepts = find_related_concepts("Explain Docker", hits=[hit], corpus=KnowledgeBaseCorpus({}))
    assert "Containers" in names(concepts)
    assert "Kubernetes" not in names(concepts)


def test_corpus_loader_handles_missing_folder(tmp_path) -> None:
    corpus = KnowledgeBaseCorpus.load(tmp_path / "missing")
    assert corpus.documents == {}
    assert corpus.find_sources(CONCEPT_RULES["docker"][0].pattern) == ()
