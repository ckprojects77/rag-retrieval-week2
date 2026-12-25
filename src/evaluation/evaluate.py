"""Retrieval quality evaluation for all six Week 2 strategies.

Usage (offline mock embeddings, no API key)::

    python -m src.evaluation.evaluate --embeddings mock

Real Gemini question embeddings against the real local index::

    python -m src.evaluation.evaluate --embeddings real --output output/eval_retrieval.json

The script loads the labelled dataset in ``test_questions.json``, checks
every expected chunk ID and source against the actual chunks file, runs the
same six-strategy retrieval manager on every question with the same Top-K,
and reports Precision@K, Recall@K, Hit Rate@K, MRR and latency mean/median/P95
per strategy.

Settings shared by all strategies: ``top_k`` defaults to 4 and local
reranking is not applied, so the numbers describe each raw retrieval strategy.
The metadata strategy needs a filter; it receives the question's category
(``cloud`` or ``devops``) and no query ranking, because it is a filter
strategy. Every other strategy receives the question text with no filter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.common import PipelineError
from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.logging_utils import redact_secrets
from src.evaluation.metrics import (
    METRICS_VERSION,
    evaluate_strategy_metrics,
    score_question,
)
from src.retrievers import MAX_TOP_K, RetrievalManager, validate_top_k
from src.retrievers.manager import RETRIEVAL_STRATEGIES

EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_PATH = EVALUATION_DIR / "test_questions.json"
ALLOWED_CATEGORIES = ("cloud", "devops")
GENERATED_AT_PREFIX = "evaluation"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_chunks(path: Path | str = DEFAULT_OUTPUT_FILE) -> list[dict[str, Any]]:
    """Load chunk records from a JSONL file.

    Raises:
        FileNotFoundError: When the chunks file does not exist.
        ValueError: When a line is not a JSON object with chunk_id/source.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {file_path}. Run the ingestion pipeline first."
        )
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Chunks file line {line_number} is not valid JSON."
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Chunks file line {line_number} is not a JSON object."
                )
            chunk_id = record.get("chunk_id")
            source = record.get("source")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    f"Chunks file line {line_number} has no chunk_id."
                )
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    f"Chunks file line {line_number} has no source."
                )
            records.append(record)
    if not records:
        raise ValueError(f"Chunks file is empty: {file_path}")
    return records


def file_sha256(path: Path | str) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk_source_map(chunks: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Return ``chunk_id -> source file name`` for the actual corpus."""
    mapping: dict[str, str] = {}
    for record in chunks:
        chunk_id = str(record.get("chunk_id", "")).strip()
        source = str(record.get("source", "")).strip()
        if chunk_id:
            mapping[chunk_id] = source
    return mapping


def load_dataset(path: Path | str = DEFAULT_QUESTIONS_PATH) -> dict[str, Any]:
    """Load and shape-check the retrieval evaluation dataset."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evaluation dataset is not valid JSON: {file_path}") from exc
    if not isinstance(data, dict):
        raise ValueError("Evaluation dataset must be a JSON object.")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset needs a non-empty questions list.")
    return data


def validate_dataset(
    dataset: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    *,
    chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
) -> dict[str, Any]:
    """Validate the dataset against the actual knowledge-base chunks.

    Returns a summary dictionary. Raises ``ValueError`` for a missing field,
    a duplicate question ID, an unknown topic or category, or an expected
    chunk ID or source that does not exist in the real corpus.
    """
    if not isinstance(dataset, Mapping):
        raise ValueError("Evaluation dataset must be a mapping.")
    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset needs a non-empty questions list.")

    sources_by_chunk = chunk_source_map(chunks)
    all_sources = set(sources_by_chunk.values())
    if not all_sources:
        raise ValueError("The chunks file contains no source names.")

    declared_topics = dataset.get("topics")
    if not isinstance(declared_topics, list) or not declared_topics:
        raise ValueError("Evaluation dataset needs a non-empty topics list.")
    topic_set = {str(topic).strip() for topic in declared_topics if str(topic).strip()}
    if not topic_set:
        raise ValueError("Evaluation dataset topics list has no usable values.")

    seen_ids: set[str] = set()
    seen_topics: set[str] = set()
    seen_chunks: set[str] = set()
    chunk_total = 0
    for position, question in enumerate(questions, start=1):
        if not isinstance(question, Mapping):
            raise ValueError(f"Question {position} must be an object.")
        qid = question.get("id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Question {position} has no id.")
        qid = qid.strip()
        if qid in seen_ids:
            raise ValueError(f"Duplicate question id: {qid}")
        seen_ids.add(qid)

        text = question.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Question {qid} has no question text.")
        topic = question.get("topic")
        if not isinstance(topic, str) or topic.strip() not in topic_set:
            raise ValueError(
                f"Question {qid} has unknown topic {topic!r}. "
                f"Allowed topics: {', '.join(sorted(topic_set))}."
            )
        seen_topics.add(topic.strip())
        category = question.get("category")
        if category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Question {qid} has invalid category {category!r}. "
                f"Choose from: {', '.join(ALLOWED_CATEGORIES)}."
            )

        expected_sources = question.get("expected_sources")
        if (
            not isinstance(expected_sources, list)
            or not expected_sources
            or any(not isinstance(s, str) or not s.strip() for s in expected_sources)
        ):
            raise ValueError(
                f"Question {qid} needs a non-empty expected_sources list."
            )
        expected_sources_clean = [s.strip() for s in expected_sources]
        unknown_sources = [s for s in expected_sources_clean if s not in all_sources]
        if unknown_sources:
            raise ValueError(
                f"Question {qid} names source(s) not in the corpus: "
                f"{', '.join(unknown_sources)}."
            )

        expected_chunks = question.get("expected_chunk_ids")
        if (
            not isinstance(expected_chunks, list)
            or not expected_chunks
            or any(not isinstance(c, str) or not c.strip() for c in expected_chunks)
        ):
            raise ValueError(
                f"Question {qid} needs a non-empty expected_chunk_ids list."
            )
        expected_chunks_clean = [c.strip() for c in expected_chunks]
        if len(set(expected_chunks_clean)) != len(expected_chunks_clean):
            raise ValueError(f"Question {qid} repeats an expected chunk ID.")
        for chunk_id in expected_chunks_clean:
            if chunk_id not in sources_by_chunk:
                raise ValueError(
                    f"Question {qid} expects chunk {chunk_id!r}, which is not "
                    "in the chunks file."
                )
            if sources_by_chunk[chunk_id] not in expected_sources_clean:
                raise ValueError(
                    f"Question {qid} expects chunk {chunk_id!r} from source "
                    f"{sources_by_chunk[chunk_id]!r}, but that source is not "
                    "in expected_sources."
                )
        seen_chunks.update(expected_chunks_clean)
        chunk_total += len(expected_chunks_clean)

    missing_topics = sorted(topic_set - seen_topics)
    if missing_topics:
        raise ValueError(
            "Dataset does not cover every declared topic. Missing: "
            + ", ".join(missing_topics)
            + "."
        )

    corpus_meta = dataset.get("corpus")
    if isinstance(corpus_meta, Mapping):
        declared_count = corpus_meta.get("chunk_count")
        if declared_count is not None and declared_count != len(chunks):
            raise ValueError(
                f"Dataset expects {declared_count} chunks, but the chunks file "
                f"has {len(chunks)}."
            )
        declared_sha = corpus_meta.get("chunks_sha256")
        if isinstance(declared_sha, str) and declared_sha.strip():
            actual_path = Path(chunks_path)
            if actual_path.exists():
                actual_sha = file_sha256(actual_path)
                if actual_sha != declared_sha.strip():
                    raise ValueError(
                        "Chunks file SHA-256 does not match the dataset corpus "
                        "record. Re-label the dataset for the new corpus."
                    )

    return {
        "version": str(dataset.get("version", "unknown")),
        "question_count": len(questions),
        "topic_count": len(seen_topics),
        "topics": sorted(seen_topics),
        "chunk_count": len(chunks),
        "source_count": len(all_sources),
        "labelled_chunk_references": chunk_total,
        "distinct_labelled_chunks": len(seen_chunks),
    }


class DeterministicHashEmbeddings:
    """Deterministic offline embeddings for reproducible mock runs.

    Every token is hashed into a fixed-size vector with a signed weight, then
    the vector is L2-normalised. The vectors are not Gemini embeddings and are
    only used to exercise the code path offline. Results from this backend
    must not be reported as real semantic retrieval quality.
    """

    model = "mock:deterministic_hash"
    dimension = 3072

    def __init__(self, dimension: int = 3072) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 8:
            raise ValueError("dimension must be a whole number of 8 or greater.")
        self.dimension = dimension
        self.document_calls = 0
        self.query_calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(str(text).lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimension
            sign = 1.0 if (value >> 63) == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(item * item for item in vector))
        if norm <= 0:
            return [1.0 / math.sqrt(self.dimension)] * self.dimension
        return [item / norm for item in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


def create_evaluation_embeddings(kind: str):
    """Return ``(embeddings, description)`` for ``real`` or ``mock``."""
    normalized = str(kind or "").strip().lower()
    if normalized == "mock":
        return (
            DeterministicHashEmbeddings(),
            "mock: deterministic 3072-dim hash embeddings (offline, not Gemini)",
        )
    if normalized == "real":
        from src.embeddings import create_embeddings

        embeddings = create_embeddings()
        return (
            embeddings,
            f"real: Gemini embedding service ({getattr(embeddings, 'model', 'unknown')})",
        )
    raise ValueError("embeddings must be 'real' or 'mock'.")


def build_manager(
    embeddings,
    *,
    chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    vectorstore_dir: Path | str = VECTORSTORE_DIR,
) -> RetrievalManager:
    """Create one retrieval manager shared by every evaluation question."""
    return RetrievalManager(
        embeddings=embeddings,
        chunks_path=chunks_path,
        index_dir=index_dir,
        collection_name=collection_name,
        vectorstore_dir=vectorstore_dir,
        check_index_metadata=True,
    )


def _question_filters(question: Mapping[str, Any], strategy: str) -> dict[str, Any] | None:
    if strategy == "metadata":
        return {"category": question["category"]}
    return None


def run_retrieval_evaluation(
    manager: RetrievalManager,
    questions: Sequence[Mapping[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    strategies: Iterable[str] = RETRIEVAL_STRATEGIES,
    embedding_description: str = "",
    dataset_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all strategies on the labelled questions and return a report.

    Every call uses the same ``top_k`` and one shared manager. Latency is
    measured with a monotonic wall clock around ``manager.retrieve``.
    """
    limit = validate_top_k(top_k, max_top_k=MAX_TOP_K)
    selected = [str(strategy) for strategy in strategies]
    if not selected:
        raise ValueError("At least one strategy is required.")
    if not questions:
        raise ValueError("At least one evaluation question is required.")

    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question in questions:
        qid = str(question["id"])
        text = str(question["question"])
        relevant = [str(item) for item in question["expected_chunk_ids"]]
        for strategy in selected:
            filters = _question_filters(question, strategy)
            started = time.perf_counter()
            result = manager.retrieve(
                text,
                top_k=limit,
                filters=filters,
                strategy=strategy,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            retrieved = [hit.chunk_id for hit in result.hits]
            row = {
                "question_id": qid,
                "topic": str(question.get("topic", "")),
                "strategy": strategy,
                "retrieved_ids": retrieved,
                "relevant_ids": relevant,
                "top_k": limit,
                "latency_ms": latency_ms,
                "retriever_reported_ms": result.duration_seconds * 1000.0,
                "hit_count": len(result.hits),
                "partial": bool(result.partial),
                "reason": result.reason,
                "filters": filters,
            }
            rows.append(row)
            scored = score_question(row)
            details.append(
                {
                    "question_id": qid,
                    "strategy": strategy,
                    "retrieved_ids": retrieved,
                    "relevant_ids": relevant,
                    "relevant_in_top_k": [
                        chunk_id
                        for chunk_id in retrieved[:limit]
                        if chunk_id in set(relevant)
                    ],
                    "precision_at_k": round(float(scored["precision_at_k"]), 6),
                    "recall_at_k": round(float(scored["recall_at_k"]), 6),
                    "hit_at_k": round(float(scored["hit_rate_at_k"]), 6),
                    "mrr": round(float(scored["mrr"]), 6),
                    "latency_ms": round(latency_ms, 4),
                    "partial": bool(result.partial),
                    "reason": result.reason,
                }
            )

    metrics = evaluate_strategy_metrics(rows, top_k=limit)
    ordered_strategies = [
        metrics[name] for name in selected if name in metrics
    ]
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics_version": METRICS_VERSION,
        "dataset": dict(dataset_meta) if dataset_meta else {
            "question_count": len(questions),
        },
        "settings": {
            "top_k": limit,
            "rerank": False,
            "metadata_filter": "category from each question",
            "shared_manager": True,
            "rank_metric_convention": (
                "mean over questions with a non-empty relevant set; "
                "P95 uses nearest-rank without interpolation"
            ),
        },
        "embeddings": embedding_description,
        "question_count": len(questions),
        "strategies": [item.as_dict() for item in ordered_strategies],
        "details": details,
    }
    return report


def format_summary(report: Mapping[str, Any]) -> str:
    """Return a plain-text table for the console."""
    lines = [
        f"Retrieval evaluation - {report.get('question_count', 0)} questions, "
        f"top_k={report.get('settings', {}).get('top_k', '?')}",
        f"Embeddings: {report.get('embeddings', '')}",
        "",
        f"{'Strategy':<10} {'P@K':>7} {'R@K':>7} {'Hit@K':>7} {'MRR':>7} "
        f"{'Mean ms':>9} {'Median ms':>10} {'P95 ms':>9}",
    ]
    for item in report.get("strategies", []):
        latency = item.get("latency_ms", {})
        lines.append(
            f"{item['strategy']:<10} "
            f"{item['precision_at_k']:>7.3f} "
            f"{item['recall_at_k']:>7.3f} "
            f"{item['hit_rate_at_k']:>7.3f} "
            f"{item['mrr']:>7.3f} "
            f"{latency.get('mean_ms', 0.0):>9.2f} "
            f"{latency.get('median_ms', 0.0):>10.2f} "
            f"{latency.get('p95_ms', 0.0):>9.2f}"
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all six retrieval strategies on the labelled question set."
        )
    )
    parser.add_argument(
        "--embeddings",
        choices=("real", "mock"),
        default="mock",
        help="Question embedding backend (mock is offline and deterministic).",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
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
        "--output",
        default="",
        help="Optional path for the full JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        dataset = load_dataset(args.questions)
        chunks = load_chunks(args.chunks)
        dataset_meta = validate_dataset(dataset, chunks, chunks_path=args.chunks)
        embeddings, description = create_evaluation_embeddings(args.embeddings)
        manager = build_manager(
            embeddings,
            chunks_path=args.chunks,
            index_dir=args.index_dir,
            collection_name=args.collection,
            vectorstore_dir=args.vectorstore_dir,
        )
        report = run_retrieval_evaluation(
            manager,
            dataset["questions"],
            top_k=args.top_k,
            strategies=args.strategies,
            embedding_description=description,
            dataset_meta=dataset_meta,
        )
    except (ValueError, OSError, RuntimeError, PipelineError) as exc:
        safe = redact_secrets(str(exc)).strip() or type(exc).__name__
        print(f"Evaluation failed: {safe}", file=sys.stderr)
        return 1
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
    "ALLOWED_CATEGORIES",
    "DEFAULT_QUESTIONS_PATH",
    "DeterministicHashEmbeddings",
    "build_manager",
    "chunk_source_map",
    "create_evaluation_embeddings",
    "file_sha256",
    "format_summary",
    "load_chunks",
    "load_dataset",
    "main",
    "run_retrieval_evaluation",
    "validate_dataset",
]
