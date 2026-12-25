"""Retrieval evaluation metrics for the CloudOps Knowledge Navigator.

A "retrieved document" is one retrieved chunk from the Week 2 knowledge base.
Ground truth in :mod:`src.evaluation.evaluate` lists the chunk IDs that contain
direct answer evidence for each question.

Conventions (the same convention is used for every strategy):

* ``retrieved_ids`` is the ranked list returned by one strategy call, best
  first. Duplicate IDs are ignored after their first appearance.
* ``relevant_ids`` is the set of ground-truth relevant chunk IDs.
* Precision@K = relevant chunks in the top K / K. Missing results count as
  not relevant, so K is always the requested K.
* Recall@K = relevant chunks in the top K / total relevant chunks.
* Hit@K = 1 when at least one relevant chunk is in the top K, else 0.
* Reciprocal rank = 1 / rank of the first relevant chunk, or 0 when no
  relevant chunk is returned.
* A question with an empty relevant set cannot be scored. The single-question
  helpers return 0.0 for it, and the aggregate helpers exclude it from the
  metric means and report the count separately as ``unjudged_questions``.
* Latency uses milliseconds measured around one retrieval call. Mean, median
  and P95 are reported. P95 uses the nearest-rank method on the sorted
  samples: position ``ceil(0.95 * n)`` (1-based), without interpolation.

No metric here calls a model or a database. The functions are pure and
deterministic so the tests can check exact values.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

METRICS_VERSION = "1.0"

_RANK_METRICS = ("precision_at_k", "recall_at_k", "hit_rate_at_k", "mrr")


def _clean_ids(ids: Iterable[Any], name: str) -> list[str]:
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
        raise ValueError(f"{name} must be a sequence of chunk IDs.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must contain non-empty text IDs.")
        text = item.strip()
        if text not in seen:
            seen.add(text)
            cleaned.append(text)
    return cleaned


def _validate_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a whole number of 1 or greater.")
    return k


def relevant_in_top_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> list[str]:
    """Return relevant chunk IDs found in the top K, in retrieval order."""
    limit = _validate_k(k)
    retrieved = _clean_ids(retrieved_ids, "retrieved_ids")
    relevant = set(_clean_ids(relevant_ids, "relevant_ids"))
    return [chunk_id for chunk_id in retrieved[:limit] if chunk_id in relevant]


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Relevant chunks in the top K divided by K."""
    limit = _validate_k(k)
    return len(relevant_in_top_k(retrieved_ids, relevant_ids, limit)) / limit


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Relevant chunks in the top K divided by all relevant chunks."""
    limit = _validate_k(k)
    relevant = set(_clean_ids(relevant_ids, "relevant_ids"))
    if not relevant:
        return 0.0
    found = relevant_in_top_k(retrieved_ids, relevant, limit)
    return len(found) / len(relevant)


def hit_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """1.0 when at least one relevant chunk is in the top K, else 0.0."""
    limit = _validate_k(k)
    return 1.0 if relevant_in_top_k(retrieved_ids, relevant_ids, limit) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> float:
    """1 / rank of the first relevant chunk, or 0.0 when none is returned."""
    retrieved = _clean_ids(retrieved_ids, "retrieved_ids")
    relevant = set(_clean_ids(relevant_ids, "relevant_ids"))
    if not relevant:
        return 0.0
    for position, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    """Nearest-rank percentile without interpolation.

    ``percent`` is from 0 to 100. An empty input returns 0.0.
    """
    if isinstance(percent, bool) or not isinstance(percent, (int, float)):
        raise ValueError("percent must be a number from 0 to 100.")
    if not 0 <= float(percent) <= 100:
        raise ValueError("percent must be a number from 0 to 100.")
    cleaned = [float(value) for value in values]
    if not cleaned:
        return 0.0
    if any(not math.isfinite(value) for value in cleaned):
        raise ValueError("values must be finite numbers.")
    ordered = sorted(cleaned)
    rank = max(1, math.ceil((float(percent) / 100.0) * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def latency_stats(samples_ms: Iterable[float]) -> dict[str, float]:
    """Return mean, median, P95, min and max latency for one sample set."""
    samples = [float(value) for value in samples_ms]
    if any(not math.isfinite(value) or value < 0 for value in samples):
        raise ValueError("Latency samples must be finite, non-negative numbers.")
    if not samples:
        return {
            "count": 0.0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": float(len(samples)),
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": percentile(samples, 95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


@dataclass(frozen=True)
class StrategyMetrics:
    """Aggregate retrieval metrics for one strategy."""

    strategy: str
    top_k: int
    question_count: int
    evaluated_questions: int
    unjudged_questions: int
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    hit_rate_at_k: float = 0.0
    mrr: float = 0.0
    latency_ms: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["latency_ms"] = {
            key: round(float(value), 4)
            for key, value in self.latency_ms.items()
        }
        for name in _RANK_METRICS:
            data[name] = round(float(data[name]), 6)
        return data


def _row_values(
    row: Mapping[str, Any],
    *,
    k: int | None = None,
) -> tuple[list[str], list[str], float]:
    if not isinstance(row, Mapping):
        raise ValueError("Each result row must be a mapping.")
    retrieved = row.get("retrieved_ids")
    relevant = row.get("relevant_ids")
    if retrieved is None or relevant is None:
        raise ValueError(
            "Each result row needs retrieved_ids and relevant_ids."
        )
    limit = _validate_k(row.get("top_k") if k is None else k)
    latency = row.get("latency_ms", 0.0)
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError("latency_ms must be a number.")
    return (
        _clean_ids(retrieved, "retrieved_ids"),
        _clean_ids(relevant, "relevant_ids"),
        limit,
    )


def score_question(
    row: Mapping[str, Any],
    *,
    k: int | None = None,
) -> dict[str, float | bool | int]:
    """Score one question row with all rank metrics."""
    retrieved, relevant, limit = _row_values(row, k=k)
    judged = bool(relevant)
    return {
        "judged": judged,
        "k": limit,
        "precision_at_k": precision_at_k(retrieved, relevant, limit) if judged else 0.0,
        "recall_at_k": recall_at_k(retrieved, relevant, limit) if judged else 0.0,
        "hit_rate_at_k": hit_at_k(retrieved, relevant, limit) if judged else 0.0,
        "mrr": reciprocal_rank(retrieved, relevant) if judged else 0.0,
    }


def aggregate_strategy(
    strategy: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    top_k: int | None = None,
) -> StrategyMetrics:
    """Aggregate question rows for one strategy.

    Only rows with at least one relevant chunk are included in the metric
    means. Latency uses every row that has a measured latency, including
    unjudged rows, when present.
    """
    limit_default = _validate_k(top_k) if top_k is not None else None
    row_list = list(rows)
    if not row_list:
        return StrategyMetrics(
            strategy=strategy,
            top_k=limit_default or 0,
            question_count=0,
            evaluated_questions=0,
            unjudged_questions=0,
            latency_ms=latency_stats([]),
        )

    precisions: list[float] = []
    recalls: list[float] = []
    hits: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    unjudged = 0
    top_k_value = limit_default

    for row in row_list:
        retrieved, relevant, limit = _row_values(row, k=limit_default)
        if top_k_value is None:
            top_k_value = limit
        latency = float(row.get("latency_ms", 0.0))
        if row.get("latency_measured", True):
            latencies.append(latency)
        if not relevant:
            unjudged += 1
            continue
        precisions.append(precision_at_k(retrieved, relevant, limit))
        recalls.append(recall_at_k(retrieved, relevant, limit))
        hits.append(hit_at_k(retrieved, relevant, limit))
        reciprocal_ranks.append(reciprocal_rank(retrieved, relevant))

    evaluated = len(precisions)
    if evaluated == 0:
        means = (0.0, 0.0, 0.0, 0.0)
    else:
        means = (
            statistics.fmean(precisions),
            statistics.fmean(recalls),
            statistics.fmean(hits),
            statistics.fmean(reciprocal_ranks),
        )

    return StrategyMetrics(
        strategy=strategy,
        top_k=top_k_value or 0,
        question_count=len(row_list),
        evaluated_questions=evaluated,
        unjudged_questions=unjudged,
        precision_at_k=means[0],
        recall_at_k=means[1],
        hit_rate_at_k=means[2],
        mrr=means[3],
        latency_ms=latency_stats(latencies),
    )


def evaluate_strategy_metrics(
    rows: Iterable[Mapping[str, Any]],
    *,
    top_k: int | None = None,
) -> dict[str, StrategyMetrics]:
    """Group rows by ``strategy`` and aggregate each group in stable order."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Each result row must be a mapping.")
        name = row.get("strategy")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each result row needs a strategy name.")
        groups.setdefault(name.strip(), []).append(row)
    return {
        name: aggregate_strategy(name, group, top_k=top_k)
        for name, group in groups.items()
    }


__all__ = [
    "METRICS_VERSION",
    "StrategyMetrics",
    "aggregate_strategy",
    "evaluate_strategy_metrics",
    "hit_at_k",
    "latency_stats",
    "percentile",
    "precision_at_k",
    "reciprocal_rank",
    "recall_at_k",
    "relevant_in_top_k",
    "score_question",
]
