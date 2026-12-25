"""Stage-by-stage pipeline performance measurement for Day 6.

Modes:

* ``mock`` - deterministic mock embeddings + fake answer model. It measures
  the pipeline code and the local index only. These timings are not Gemini
  timings and must not be reported as model performance.
* ``real-embeddings`` - real Gemini question embeddings + fake answer model.
  This separates embedding and retrieval latency from answer generation.
* ``real-generation`` - real Gemini question embeddings + real Gemini answer
  generation. Use ``--limit-questions`` and ``--sleep`` to respect quota.

Usage::

    python -m src.evaluation.performance --mode mock
    python -m src.evaluation.performance --mode real-embeddings --output evaluation_perf_embeddings.json
    python -m src.evaluation.performance --mode real-generation --limit-questions 2 --sleep 3 --output evaluation_perf_generation.json

Each run uses :class:`~src.generation.pipeline.CloudOpsPipeline` so the
measured stages are the real application stages: retrieval, reranking,
context building, generation, recommendations and total.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.common import PipelineError
from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.evaluation.evaluate import (
    DEFAULT_QUESTIONS_PATH,
    DeterministicHashEmbeddings,
    load_dataset,
    validate_dataset,
    load_chunks,
)
from src.evaluation.metrics import latency_stats
from src.generation.pipeline import CloudOpsPipeline
from src.generation.token_manager import (
    MAX_CUSTOM_TOKENS,
    MIN_CUSTOM_TOKENS,
    RESPONSE_LENGTHS,
)
from src.logging_utils import redact_secrets
from src.retrievers import MAX_TOP_K, validate_top_k
from src.retrievers.manager import RETRIEVAL_STRATEGIES

STAGES: tuple[str, ...] = (
    "retrieval",
    "rerank",
    "context",
    "generation",
    "recommendations",
    "total",
)
"""Stage names recorded by the pipeline timings dictionary."""

BENCHMARK_ANSWER = (
    "## Answer\n\n"
    "This benchmark answer cites the first retrieved context segment [1].\n"
)


class BenchmarkLLM:
    """Fake answer model for timing runs that do not need real generation."""

    def __init__(self, reply: str = BENCHMARK_ANSWER) -> None:
        self.reply = reply
        self.calls = 0

    def invoke(self, prompt: str):
        from langchain_core.messages import AIMessage

        self.calls += 1
        return AIMessage(content=self.reply)


def create_generation_backend(mode: str) -> tuple[str, Any, str]:
    """Return ``(label, llm_argument, description)`` for the selected mode."""
    normalized = str(mode or "").strip().lower()
    if normalized in ("mock", "real-embeddings"):
        llm = BenchmarkLLM()
        return (
            "mock",
            llm,
            "mock: BenchmarkLLM returns a fixed answer with one citation",
        )
    if normalized == "real-generation":
        return (
            "real",
            None,
            "real: Gemini answer model from GEMINI_ANSWER_MODEL",
        )
    raise ValueError(
        "mode must be mock, real-embeddings or real-generation."
    )


def create_pipeline(
    mode: str,
    *,
    chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    vectorstore_dir: Path | str = VECTORSTORE_DIR,
) -> tuple[CloudOpsPipeline, str, str]:
    """Build a pipeline for one performance mode.

    Returns ``(pipeline, embeddings_description, generation_description)``.
    """
    normalized = str(mode or "").strip().lower()
    if normalized == "mock":
        embeddings = DeterministicHashEmbeddings()
        embeddings_description = (
            "mock: deterministic 3072-dim hash embeddings (not Gemini)"
        )
    elif normalized in ("real-embeddings", "real-generation"):
        from src.embeddings import create_embeddings

        embeddings = create_embeddings()
        embeddings_description = (
            "real: Gemini embedding service "
            f"({getattr(embeddings, 'model', 'unknown')})"
        )
    else:
        raise ValueError(
            "mode must be mock, real-embeddings or real-generation."
        )
    _, llm, generation_description = create_generation_backend(normalized)
    pipeline = CloudOpsPipeline(
        embeddings=embeddings,
        llm=llm,
        chunks_path=chunks_path,
        index_dir=index_dir,
        collection_name=collection_name,
        vectorstore_dir=vectorstore_dir,
        check_index_metadata=True,
    )
    return pipeline, embeddings_description, generation_description


def run_performance_measurement(
    pipeline: CloudOpsPipeline,
    questions: Sequence[Mapping[str, Any]],
    *,
    strategies: Sequence[str] = RETRIEVAL_STRATEGIES,
    top_k: int = DEFAULT_TOP_K,
    response_length: str = "detailed",
    custom_tokens: int | None = None,
    sleep_seconds: float = 0.0,
    warmup: bool = True,
) -> dict[str, Any]:
    """Run the pipeline and return per-strategy stage latency statistics."""
    if not questions:
        raise ValueError("At least one question is required.")
    if not strategies:
        raise ValueError("At least one strategy is required.")
    limit = validate_top_k(top_k, max_top_k=MAX_TOP_K)
    if response_length not in RESPONSE_LENGTHS:
        raise ValueError(
            f"response_length must be one of: {', '.join(RESPONSE_LENGTHS)}."
        )
    if response_length == "custom":
        if custom_tokens is None or not (
            MIN_CUSTOM_TOKENS <= int(custom_tokens) <= MAX_CUSTOM_TOKENS
        ):
            raise ValueError(
                "custom_tokens is required for the custom response length."
            )
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds must be 0 or greater.")

    runs: list[dict[str, Any]] = []
    warmup_runs = 0
    if warmup:
        # One discarded semantic run absorbs one-time imports, the first
        # ChromaDB query and lazy caches. The neutral question is not part of
        # the evaluation dataset.
        pipeline.run(
            "How does Docker work?",
            strategy="semantic",
            top_k=limit,
            response_length=response_length,
            custom_tokens=(
                int(custom_tokens) if response_length == "custom" else None
            ),
        )
        warmup_runs = 1
    for question in questions:
        qid = str(question["id"])
        text = str(question["question"])
        category = str(question["category"])
        for strategy in strategies:
            filters: dict[str, Any] = {}
            if strategy == "metadata":
                filters["category"] = category
            started = time.perf_counter()
            result = pipeline.run(
                text,
                strategy=strategy,
                top_k=limit,
                filters=filters or None,
                response_length=response_length,
                custom_tokens=(
                    int(custom_tokens) if response_length == "custom" else None
                ),
            )
            wall_ms = (time.perf_counter() - started) * 1000.0
            timings_ms = result.timings_ms
            usage = result.token_usage
            runs.append(
                {
                    "question_id": qid,
                    "strategy": strategy,
                    "wall_ms": wall_ms,
                    "timings_ms": timings_ms,
                    "hits": len(result.hits),
                    "reranked": bool(result.reranked),
                    "partial": bool(result.partial),
                    "context_tokens": usage["context_tokens"],
                    "prompt_tokens_estimate": usage["prompt_tokens_estimate"],
                    "answer_tokens_estimate": usage["answer_tokens_estimate"],
                    "provider_token_usage": usage["provider_token_usage"],
                    "warnings": list(result.warnings),
                }
            )
            if sleep_seconds:
                time.sleep(sleep_seconds)

    summary: list[dict[str, Any]] = []
    for strategy in strategies:
        group = [run for run in runs if run["strategy"] == strategy]
        if not group:
            continue
        stage_stats = {
            stage: _rounded_stats(
                [run["timings_ms"].get(stage, 0.0) for run in group]
            )
            for stage in STAGES
        }
        provider_runs = [
            run["provider_token_usage"]
            for run in group
            if isinstance(run.get("provider_token_usage"), Mapping)
        ]
        provider_totals: dict[str, int] | None = None
        if provider_runs:
            provider_totals = {}
            for name in ("input_tokens", "output_tokens", "total_tokens"):
                values = [
                    int(item[name])
                    for item in provider_runs
                    if isinstance(item.get(name), int)
                ]
                if values:
                    provider_totals[name] = sum(values)
        summary.append(
            {
                "strategy": strategy,
                "runs": len(group),
                "wall_ms": _rounded_stats([run["wall_ms"] for run in group]),
                "stages_ms": stage_stats,
                "mean_context_tokens": round(
                    sum(run["context_tokens"] for run in group) / len(group), 2
                ),
                "mean_prompt_tokens_estimate": round(
                    sum(run["prompt_tokens_estimate"] for run in group)
                    / len(group),
                    2,
                ),
                "mean_answer_tokens_estimate": round(
                    sum(run["answer_tokens_estimate"] for run in group)
                    / len(group),
                    2,
                ),
                "provider_token_totals": provider_totals,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question_count": len(questions),
        "warmup_runs": warmup_runs,
        "strategies": summary,
        "runs": runs,
    }


def _rounded_stats(values: Sequence[float]) -> dict[str, float]:
    stats = latency_stats(values)
    return {
        key: round(float(value), 4)
        for key, value in stats.items()
    }


def format_summary(report: Mapping[str, Any]) -> str:
    """Return a plain-text stage timing table."""
    lines = [
        f"Pipeline performance - {report.get('question_count', 0)} questions, "
        f"mode={report.get('mode', '')}",
        f"Embeddings: {report.get('embeddings', '')}",
        f"Generation: {report.get('generation', '')}",
        f"Response length: {report.get('response_length', '')}, "
        f"top_k={report.get('top_k', '')}",
        "",
        f"{'Strategy':<10} {'Retrieval':>10} {'Rerank':>9} {'Context':>9} "
        f"{'Generation':>11} {'Recommend':>10} {'Total':>10}",
    ]
    for item in report.get("strategies", []):
        stages = item["stages_ms"]
        lines.append(
            f"{item['strategy']:<10} "
            f"{stages['retrieval']['mean_ms']:>10.2f} "
            f"{stages['rerank']['mean_ms']:>9.2f} "
            f"{stages['context']['mean_ms']:>9.2f} "
            f"{stages['generation']['mean_ms']:>11.2f} "
            f"{stages['recommendations']['mean_ms']:>10.2f} "
            f"{stages['total']['mean_ms']:>10.2f}"
        )
    lines.append("")
    lines.append("Values are means in milliseconds for each pipeline stage.")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure pipeline stage latency for all six strategies."
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "real-embeddings", "real-generation"),
        default="mock",
        help="Embedding and generation backend combination.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--response-length",
        choices=RESPONSE_LENGTHS,
        default="detailed",
    )
    parser.add_argument("--custom-tokens", type=int, default=None)
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS_PATH))
    parser.add_argument("--chunks", default=str(DEFAULT_OUTPUT_FILE))
    parser.add_argument("--index-dir", default=str(INDEX_DIR))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--vectorstore-dir", default=str(VECTORSTORE_DIR))
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=RETRIEVAL_STRATEGIES,
        default=list(RETRIEVAL_STRATEGIES),
    )
    parser.add_argument(
        "--limit-questions",
        type=int,
        default=0,
        help="Use only the first N questions (0 means all).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to wait between pipeline runs (for API quota).",
    )
    parser.add_argument("--output", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        dataset = load_dataset(args.questions)
        chunks = load_chunks(args.chunks)
        validate_dataset(dataset, chunks, chunks_path=args.chunks)
        questions = list(dataset["questions"])
        if args.limit_questions < 0:
            raise ValueError("limit-questions must be 0 or greater.")
        if args.limit_questions:
            questions = questions[: args.limit_questions]
        if not questions:
            raise ValueError("No questions selected for measurement.")
        pipeline, embedding_description, generation_description = (
            create_pipeline(
                args.mode,
                chunks_path=args.chunks,
                index_dir=args.index_dir,
                collection_name=args.collection,
                vectorstore_dir=args.vectorstore_dir,
            )
        )
        measured = run_performance_measurement(
            pipeline,
            questions,
            strategies=args.strategies,
            top_k=args.top_k,
            response_length=args.response_length,
            custom_tokens=args.custom_tokens,
            sleep_seconds=args.sleep,
            warmup=True,
        )
    except (ValueError, OSError, RuntimeError, PipelineError) as exc:
        safe = redact_secrets(str(exc)).strip() or type(exc).__name__
        print(f"Performance measurement failed: {safe}", file=sys.stderr)
        return 1
    report = {
        "mode": args.mode,
        "embeddings": embedding_description,
        "generation": generation_description,
        "response_length": args.response_length,
        "top_k": args.top_k,
        "questions_file": args.questions,
        **measured,
    }
    print(format_summary(report))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved report: {output_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())


__all__ = [
    "BENCHMARK_ANSWER",
    "STAGES",
    "BenchmarkLLM",
    "create_generation_backend",
    "create_pipeline",
    "format_summary",
    "main",
    "run_performance_measurement",
]
