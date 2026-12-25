"""Recommend verified learning resources for the retrieved topic.

Resources come only from the maintained catalogue in
:mod:`src.recommendations.resource_catalogue`. No resource URL is generated
from user text or model output. Topics come from query processing and from
the retrieved chunks (source file, title, heading and a short text preview).
When no supported topic is detected, the recommender returns an empty list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from src.recommendations.resource_catalogue import (
    RESOURCE_CATALOGUE,
    TOPIC_LABELS,
    ResourceCatalogueEntry,
)
from src.retrievers.base import RetrievalHit
from src.retrievers.query import QueryInfo, process_query

DEFAULT_MAX_RESOURCES = 5
MAX_RESOURCES_LIMIT = 20

TOPIC_ALIASES: dict[str, str] = {
    "ci_cd": "cicd",
    "cicd": "cicd",
    "containers": "docker",
    "infrastructure_as_code": "terraform",
    "version_control": "git",
    "linux": "linux",
    "monitoring": "monitoring",
    "networking": "networking",
    "security": "security",
    "cloud": "cloud",
    "google_cloud": "google_cloud",
    "gcp": "google_cloud",
}

SOURCE_TOPICS: dict[str, str] = {
    "aws_services.md": "aws",
    "azure.md": "azure",
    "cloud_basics.md": "cloud",
    "google_cloud.md": "google_cloud",
    "cicd.md": "cicd",
    "docker.md": "docker",
    "git_github.md": "git",
    "jenkins.md": "jenkins",
    "kubernetes.md": "kubernetes",
    "linux_commands.md": "linux",
    "monitoring.md": "monitoring",
    "networking.md": "networking",
    "security.md": "security",
    "terraform.md": "terraform",
}

_LEVEL_ORDER = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}


@dataclass(frozen=True)
class LearningResource:
    """One verified resource recommendation."""

    name: str
    technology: str
    level: str
    url: str
    description: str
    topic: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "technology": self.technology,
            "level": self.level,
            "url": self.url,
            "description": self.description,
            "topic": self.topic,
        }


def _validate_limit(limit: Any, default: int) -> int:
    if limit is None:
        return default
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_RESOURCES_LIMIT
    ):
        raise ValueError(
            "limit must be a whole number from 1 to "
            f"{MAX_RESOURCES_LIMIT}."
        )
    return limit


def _topics_from_text(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        info = process_query(text[:1000])
    except ValueError:
        return []
    return _topics_from_query_info(info)


def _topics_from_query_info(info: QueryInfo | None) -> list[str]:
    if info is None:
        return []
    topics: list[str] = []
    for name in info.technologies:
        mapped = TOPIC_ALIASES.get(name, name)
        if mapped in TOPIC_LABELS and mapped not in topics:
            topics.append(mapped)
    for name in info.domains:
        mapped = TOPIC_ALIASES.get(name)
        if mapped and mapped in TOPIC_LABELS and mapped not in topics:
            topics.append(mapped)
    return topics


def _hit_text(hit: Any) -> str:
    if isinstance(hit, Mapping):
        metadata = hit.get("metadata") if isinstance(hit.get("metadata"), Mapping) else {}
        parts = [
            str(hit.get("source") or ""),
            str(hit.get("heading_path") or ""),
            str(metadata.get("title") or ""),
        ]
        return " ".join(part for part in parts if part)
    metadata = getattr(hit, "metadata", {}) or {}
    heading = getattr(hit, "heading_path", "") or ""
    source = getattr(hit, "source", "") or ""
    title = ""
    if isinstance(metadata, Mapping):
        title = str(metadata.get("title") or "")
    return " ".join(part for part in (source, heading, title) if part)


def _topics_from_hits(hits: Iterable[Any] | None) -> list[str]:
    if hits is None:
        return []
    if isinstance(hits, (str, bytes, Mapping)):
        raise ValueError("hits must be a list of retrieval hits.")
    topics: list[str] = []
    for hit in hits:
        if isinstance(hit, RetrievalHit):
            source = hit.source
            preview = hit.text[:400]
        elif isinstance(hit, Mapping):
            source = str(hit.get("source") or "")
            preview = str(hit.get("text") or "")[:400]
        else:
            source = str(getattr(hit, "source", "") or "")
            preview = str(getattr(hit, "text", "") or "")[:400]
        mapped_source = SOURCE_TOPICS.get(source.strip().lower())
        if mapped_source and mapped_source not in topics:
            topics.append(mapped_source)
        for topic in _topics_from_text(_hit_text(hit)):
            if topic not in topics:
                topics.append(topic)
        if preview:
            for topic in _topics_from_text(preview):
                if topic in ("cloud", "security") or topic in TOPIC_LABELS:
                    if topic not in topics:
                        topics.append(topic)
    return topics


class LearningResourceRecommender:
    """Recommend catalogue resources for detected Cloud and DevOps topics."""

    def __init__(
        self,
        catalogue: Sequence[ResourceCatalogueEntry] = RESOURCE_CATALOGUE,
        *,
        max_resources: int = DEFAULT_MAX_RESOURCES,
    ) -> None:
        self.catalogue = tuple(catalogue)
        self.max_resources = _validate_limit(max_resources, DEFAULT_MAX_RESOURCES)

    def recommend(
        self,
        query: str | None = None,
        hits: Iterable[Any] | None = None,
        *,
        query_info: QueryInfo | None = None,
        limit: int | None = None,
    ) -> list[LearningResource]:
        """Return at most ``limit`` verified resources for the topic.

        Raises:
            ValueError: For an invalid query text or limit.
        """
        resolved_limit = _validate_limit(limit, self.max_resources)
        info = query_info
        if info is None and query is not None:
            info = process_query(query)

        topics = _topics_from_query_info(info)
        for topic in _topics_from_hits(hits):
            if topic not in topics:
                topics.append(topic)
        if not topics:
            return []

        by_topic: dict[str, list[ResourceCatalogueEntry]] = {}
        for topic in topics:
            entries = [entry for entry in self.catalogue if entry.topic == topic]
            entries.sort(key=lambda entry: _LEVEL_ORDER.get(entry.level, 99))
            if entries:
                by_topic[topic] = entries
        if not by_topic:
            return []

        selected: list[LearningResource] = []
        pointers = {topic: 0 for topic in by_topic}
        active_topics = [topic for topic in topics if topic in by_topic]
        while len(selected) < resolved_limit:
            progressed = False
            for topic in active_topics:
                index = pointers[topic]
                entries = by_topic[topic]
                if index >= len(entries):
                    continue
                entry = entries[index]
                pointers[topic] = index + 1
                selected.append(
                    LearningResource(
                        name=entry.name,
                        technology=entry.technology,
                        level=entry.level,
                        url=entry.url,
                        description=entry.description,
                        topic=entry.topic,
                    )
                )
                progressed = True
                if len(selected) >= resolved_limit:
                    break
            if not progressed:
                break
        return selected


def recommend_resources(
    query: str | None = None,
    hits: Iterable[Any] | None = None,
    *,
    query_info: QueryInfo | None = None,
    limit: int | None = None,
) -> list[LearningResource]:
    """Convenience wrapper around :class:`LearningResourceRecommender`."""
    return LearningResourceRecommender().recommend(
        query,
        hits,
        query_info=query_info,
        limit=limit,
    )


__all__ = [
    "DEFAULT_MAX_RESOURCES",
    "MAX_RESOURCES_LIMIT",
    "SOURCE_TOPICS",
    "TOPIC_ALIASES",
    "LearningResource",
    "LearningResourceRecommender",
    "recommend_resources",
]
