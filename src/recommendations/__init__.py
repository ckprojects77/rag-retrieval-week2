"""Day 5 recommendations: verified learning resources and related concepts."""

from __future__ import annotations

from src.recommendations.learning_resources import (
    DEFAULT_MAX_RESOURCES,
    LearningResource,
    LearningResourceRecommender,
    recommend_resources,
)
from src.recommendations.related_concepts import (
    CONCEPT_RULES,
    DEFAULT_MAX_CONCEPTS,
    KnowledgeBaseCorpus,
    RelatedConcept,
    clear_corpus_cache,
    find_related_concepts,
    get_default_corpus,
    related_concepts,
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

__all__ = [
    "ALLOWED_RESOURCE_DOMAINS",
    "CONCEPT_RULES",
    "DEFAULT_MAX_CONCEPTS",
    "DEFAULT_MAX_RESOURCES",
    "LEARNING_LEVELS",
    "RESOURCE_CATALOGUE",
    "TOPIC_LABELS",
    "KnowledgeBaseCorpus",
    "LearningResource",
    "LearningResourceRecommender",
    "RelatedConcept",
    "ResourceCatalogueEntry",
    "catalogue_snapshot",
    "clear_corpus_cache",
    "find_related_concepts",
    "get_default_corpus",
    "recommend_resources",
    "related_concepts",
    "validate_resource_url",
]
