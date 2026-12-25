"""Evaluation helpers for Week 2 Day 6.

Modules:

* :mod:`src.evaluation.metrics` - Precision@K, Recall@K, Hit Rate@K, MRR and
  latency statistics.
* :mod:`src.evaluation.evaluate` - labelled retrieval evaluation dataset
  loading, validation and the six-strategy evaluation CLI.
* :mod:`src.evaluation.answer_evaluation` - answer rubric and automated
  answer checks.
* :mod:`src.evaluation.performance` - stage-by-stage pipeline timing CLI.

Only the standard library and the project's existing dependencies are used.
"""

from __future__ import annotations

from src.evaluation.metrics import (
    METRICS_VERSION,
    StrategyMetrics,
    aggregate_strategy,
    evaluate_strategy_metrics,
    hit_at_k,
    latency_stats,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "METRICS_VERSION",
    "StrategyMetrics",
    "aggregate_strategy",
    "evaluate_strategy_metrics",
    "hit_at_k",
    "latency_stats",
    "percentile",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
