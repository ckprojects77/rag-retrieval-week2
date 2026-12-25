"""Shared offline helpers for Day 5 generation, recommendation and UI tests."""

from __future__ import annotations

from typing import Any

from src.generation.context_builder import ContextBuilder, ContextBundle
from src.retrievers.base import RetrievalHit, RetrieverResult

SIX_STRATEGIES = ("bm25", "semantic", "topk", "metadata", "mmr", "hybrid")


def make_hit(
    chunk_id: str = "docker::0000",
    text: str = (
        "Docker containers run Docker images. A Dockerfile builds an image. "
        "Use docker run to start a container."
    ),
    *,
    source: str = "docker.md",
    title: str = "Docker Basics",
    heading: str = "Docker Basics > Containers",
    category: str = "devops",
    score: float = 0.82,
    strategy: str = "semantic",
    original_score: float | None = None,
    original_rank: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> RetrievalHit:
    base_metadata: dict[str, Any] = {
        "chunk_id": chunk_id,
        "source": source,
        "source_path": f"data/{category}/{source}",
        "title": title,
        "heading_path": heading,
        "category": category,
        "file_type": "markdown",
        "chunk_index": 0,
        "strategy": "markdown",
    }
    if metadata:
        base_metadata.update(metadata)
    return RetrievalHit(
        chunk_id=chunk_id,
        text=text,
        source=source,
        score=score,
        strategy=strategy,
        metadata=base_metadata,
        source_path=f"data/{category}/{source}",
        heading_path=heading,
        category=category,
        chunk_index=0,
        original_score=original_score,
        original_rank=original_rank,
    )


def make_result(
    hits: list[RetrievalHit],
    *,
    strategy: str = "semantic",
    query: str = "Explain Docker containers",
) -> RetrieverResult:
    return RetrieverResult(
        query=query,
        hits=list(hits),
        strategy=strategy,
        top_k=len(hits) or 4,
        min_score=0.0,
        best_score=hits[0].score if hits else None,
        candidates_seen=len(hits),
    )


def six_strategy_results() -> dict[str, RetrieverResult]:
    topics = {
        "bm25": ("docker::0000", "Docker containers run images.", "docker.md", "Docker Basics > Containers"),
        "semantic": ("k8s::0000", "Kubernetes pods run containers.", "kubernetes.md", "Kubernetes Basics > Pods"),
        "topk": ("aws::0000", "AWS EC2 provides instances.", "aws_services.md", "Core AWS Services > Amazon EC2"),
        "metadata": ("linux::0000", "Linux commands help you work in a shell.", "linux_commands.md", "Linux Basics > Commands"),
        "mmr": ("terraform::0000", "Terraform uses infrastructure as code.", "terraform.md", "Terraform Basics > Workflow"),
        "hybrid": ("git::0000", "Git records commits in a repository.", "git_github.md", "Git and GitHub > Commits"),
    }
    results: dict[str, RetrieverResult] = {}
    for strategy in SIX_STRATEGIES:
        chunk_id, text, source, heading = topics[strategy]
        hit = make_hit(
            chunk_id,
            text,
            source=source,
            heading=heading,
            category="cloud" if source == "aws_services.md" else "devops",
            score=0.75,
            strategy=strategy,
        )
        results[strategy] = make_result([hit], strategy=strategy)
    return results


def make_bundle(
    texts: list[str] | None = None,
    *,
    token_budget: int = 1200,
    strategy: str = "semantic",
) -> ContextBundle:
    if texts is None:
        texts = [
            "Docker containers run Docker images. A Dockerfile builds an image.",
            "Kubernetes pods run containers on a cluster.",
        ]
    sources = [
        ("docker.md", "Docker Basics", "Docker Basics > Containers", "devops"),
        ("kubernetes.md", "Kubernetes Basics", "Kubernetes Basics > Pods", "devops"),
    ]
    hits = []
    for index, text in enumerate(texts):
        source, title, heading, category = sources[index % len(sources)]
        hits.append(
            make_hit(
                f"chunk::{index:04d}",
                text,
                source=source,
                title=title,
                heading=heading,
                category=category,
                score=0.9 - index * 0.05,
                strategy=strategy,
            )
        )
    return ContextBuilder(token_budget=token_budget).build(make_result(hits, strategy=strategy))


class BindFakeLLM:
    """Fake model with a bind method that records max_output_tokens."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.bound_options: list[dict[str, Any]] = []
        self.bound_prompts: list[str] = []

    def invoke(self, prompt: str):
        from langchain_core.messages import AIMessage

        self.prompts.append(prompt)
        return AIMessage(content=self.reply)

    def bind(self, **kwargs: Any):
        self.bound_options.append(dict(kwargs))
        parent = self

        class Bound:
            def invoke(self, prompt: str):
                from langchain_core.messages import AIMessage

                parent.bound_prompts.append(prompt)
                return AIMessage(content=parent.reply)

        return Bound()


class UsageFakeLLM:
    """Fake model that returns usage metadata like a provider response."""

    def __init__(self, reply: str, usage: dict[str, int]) -> None:
        from langchain_core.messages import AIMessage

        self._response = AIMessage(
            content=reply,
            usage_metadata=usage,
        )
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return self._response
