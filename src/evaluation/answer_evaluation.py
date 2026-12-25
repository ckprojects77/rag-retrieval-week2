"""Answer quality evaluation for the complete RAG pipeline.

Three kinds of evidence are kept separate and must not be mixed:

1. **Automated checks** (this module): refusal behaviour, citation validity,
   citation-to-context mapping, a word-overlap grounding heuristic, expected
   key-term coverage and uncited sentence counts. They are deterministic and
   can run offline with a fake model.
2. **Mock runs**: fake embeddings and a fake model exercise the code path
   only. They are not evidence of real Gemini answer quality.
3. **Reviewed answers**: a reviewer reads each real answer beside the
   retrieved context and scores the seven rubric criteria from 1 to 5. The
   automated heuristic does not replace that review.

Human-review rubric (1 = poor, 5 = excellent):

* **factual_correctness** - facts match the retrieved knowledge-base text;
  no invented commands, numbers, versions or claims.
* **context_grounding** - the answer stays inside the retrieved context and
  does not present unsupported claims as knowledge-base facts.
* **citation_correctness** - every cited [n] exists in the context and
  supports the sentence it marks; no invented source.
* **completeness** - the answer covers the supported parts of the question
  and states what the context does not support.
* **relevance** - the answer addresses the question without unrelated filler.
* **insufficient_information_handling** - refusal when the knowledge base is
  not enough; no guessing.
* **technical_explanation_quality** - clear beginner-friendly explanation,
  each term defined, correct depth for the requested response length.

Scale: 1 = incorrect or unsupported; 2 = mostly incorrect or missing; 3 =
partly correct with clear gaps; 4 = correct with minor gaps; 5 = correct,
complete and well explained.

Usage for real Gemini calls (quota permitting)::

    python -m src.evaluation.answer_evaluation --mode real --limit 12 --sleep 4 --output evaluation_answers_real.json

Offline mock run (not real quality evidence)::

    python -m src.evaluation.answer_evaluation --mode mock
"""

from __future__ import annotations

import argparse
import json
import re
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
    DeterministicHashEmbeddings,
    load_chunks,
)
from src.generation.answer_generator import find_meta_commentary
from src.generation.context_builder import ContextBundle
from src.generation.pipeline import CloudOpsPipeline, PipelineResult
from src.generation.token_manager import RESPONSE_LENGTHS
from src.logging_utils import redact_secrets
from src.retrievers.manager import RETRIEVAL_STRATEGIES

EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_ANSWER_QUESTIONS_PATH = EVALUATION_DIR / "answer_questions.json"

ANSWER_RUBRIC_VERSION = "1.0"

RUBRIC_CRITERIA: tuple[str, ...] = (
    "factual_correctness",
    "context_grounding",
    "citation_correctness",
    "completeness",
    "relevance",
    "insufficient_information_handling",
    "technical_explanation_quality",
)

HUMAN_RUBRIC: dict[str, dict[str, Any]] = {
    "factual_correctness": {
        "question": "Do the facts match the retrieved knowledge-base text?",
        "scale": {1: "Incorrect or invented facts", 5: "All facts correct and supported"},
    },
    "context_grounding": {
        "question": "Does the answer stay inside the retrieved context?",
        "scale": {1: "Mostly unsupported claims", 5: "Fully grounded in context"},
    },
    "citation_correctness": {
        "question": "Do the cited [n] numbers exist and support their sentences?",
        "scale": {1: "Missing or wrong citations", 5: "Every citation valid and correct"},
    },
    "completeness": {
        "question": "Does the answer cover the supported parts of the question?",
        "scale": {1: "Mostly missing", 5: "Complete and states unsupported gaps"},
    },
    "relevance": {
        "question": "Does the answer address the question without filler?",
        "scale": {1: "Off topic", 5: "Focused and relevant"},
    },
    "insufficient_information_handling": {
        "question": "Does it refuse or state limits when context is not enough?",
        "scale": {1: "Guesses or invents", 5: "Correct refusal or clear limit"},
    },
    "technical_explanation_quality": {
        "question": "Is the explanation clear, beginner-friendly and at the right depth?",
        "scale": {1: "Confusing or wrong level", 5: "Clear, defines terms, right depth"},
    },
}

_SCORE_MIN = 1
_SCORE_MAX = 5

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_HEADING_LINE_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then than so because as of to in on at by for with
    from into onto over under about between through within without before
    after during while when where which who whom whose what why how this that
    these those it its they them their there here you your we our us he she
    his her him i me my is are was were be been being am do does did done
    have has had having can could will would shall should may might must not
    no nor only also just even more most less least very too such same other
    another each every all any some many much few both either neither own
    again further once up down out off away back around near far else
    example examples however therefore thus also like via per etc
    """.split()
)

MIN_CONTENT_WORD_LENGTH = 3
GROUNDING_RATIO_THRESHOLD = 0.6
MIN_GROUNDED_OVERLAP = 0.2
MIN_UNCITED_CONTENT_WORDS = 4


def load_answer_dataset(
    path: Path | str = DEFAULT_ANSWER_QUESTIONS_PATH,
) -> dict[str, Any]:
    """Load and validate the answer evaluation question set."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Answer dataset not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Answer dataset is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Answer dataset must be a JSON object.")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Answer dataset needs a non-empty questions list.")
    seen: set[str] = set()
    for position, item in enumerate(questions, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"Answer question {position} must be an object.")
        qid = item.get("id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Answer question {position} has no id.")
        if qid in seen:
            raise ValueError(f"Duplicate answer question id: {qid}")
        seen.add(qid)
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Answer question {qid} has no question text.")
        if not isinstance(item.get("topic"), str) or not item["topic"].strip():
            raise ValueError(f"Answer question {qid} has no topic.")
        if item.get("category") not in ("cloud", "devops"):
            raise ValueError(f"Answer question {qid} has an invalid category.")
        if not isinstance(item.get("expect_insufficient"), bool):
            raise ValueError(
                f"Answer question {qid} needs expect_insufficient true or false."
            )
        terms = item.get("expected_key_terms")
        if not isinstance(terms, list) or any(
            not isinstance(term, str) or not term.strip() for term in terms
        ):
            raise ValueError(
                f"Answer question {qid} needs an expected_key_terms list."
            )
        if not item["expect_insufficient"] and not terms:
            raise ValueError(
                f"Answer question {qid} needs expected_key_terms for review."
            )
    return data


def _stem(word: str) -> str:
    if len(word) <= 3:
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    """Return lower-case content-word stems without stopwords."""
    words: set[str] = set()
    for token in _WORD_RE.findall(str(text).lower()):
        if len(token) < MIN_CONTENT_WORD_LENGTH or token in STOPWORDS:
            continue
        if token.isdigit():
            continue
        words.add(_stem(token))
    return words


def split_claim_sentences(text: str) -> list[str]:
    """Split an answer into sentences, dropping headings and code fences."""
    chunks: list[str] = []
    in_code = False
    for raw_line in str(text or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not stripped:
            continue
        if _HEADING_LINE_RE.match(raw_line):
            continue
        cleaned = _LIST_MARKER_RE.sub("", stripped)
        cleaned = re.sub(r"^\|.*\|$", "", cleaned).strip()
        cleaned = re.sub(r"\*\*|__|`", "", cleaned).strip()
        if cleaned:
            chunks.append(cleaned)
    joined = " ".join(chunks)
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(joined) if part.strip()]


def _cited_numbers(sentence: str) -> list[int]:
    numbers: list[int] = []
    for match in _CITATION_RE.finditer(sentence):
        for part in match.group(1).split(","):
            try:
                value = int(part.strip())
            except ValueError:
                continue
            if value not in numbers:
                numbers.append(value)
    return numbers


def evaluate_answer(
    spec: Mapping[str, Any],
    answer: Any,
    context: ContextBundle,
    *,
    response_length: str = "medium",
) -> dict[str, Any]:
    """Run automated answer checks for one generated answer.

    Args:
        spec: Dataset entry with ``id``, ``expect_insufficient`` and
            ``expected_key_terms``.
        answer: ``GeneratedAnswer`` from the answer generator.
        context: ``ContextBundle`` used for the answer.
        response_length: Requested response length label.

    Returns:
        A JSON-friendly dictionary with individual checks and an
        ``automated_pass`` flag. The grounding check is a word-overlap
        heuristic and is reported separately from citation validity.
    """
    if not isinstance(context, ContextBundle):
        raise ValueError("context must be a ContextBundle.")
    for attribute in ("text", "insufficient", "citations"):
        if not hasattr(answer, attribute):
            raise ValueError("answer must be a GeneratedAnswer.")

    text = str(getattr(answer, "text", "") or "")
    insufficient = bool(getattr(answer, "insufficient", False))
    expect_insufficient = bool(spec.get("expect_insufficient", False))
    lower_text = text.lower()

    segments = {segment.number: segment for segment in context.segments}
    citations = list(getattr(answer, "citations", []))
    citation_numbers = [int(citation.number) for citation in citations]
    mapping_problems: list[str] = []
    # A refusal has no citations, so the segment-number mapping check applies
    # only when the answer cites the context.
    if citations and citation_numbers != list(range(1, len(context.segments) + 1)):
        mapping_problems.append(
            "Citation numbers do not match the context segment numbers."
        )
    for citation in citations:
        segment = segments.get(int(citation.number))
        if segment is None:
            mapping_problems.append(
                f"Citation [{citation.number}] has no context segment."
            )
            continue
        if citation.chunk_id != segment.chunk_id:
            mapping_problems.append(
                f"Citation [{citation.number}] chunk_id does not match segment."
            )
        if citation.source != segment.source:
            mapping_problems.append(
                f"Citation [{citation.number}] source does not match segment."
            )
        if not citation.source:
            mapping_problems.append(
                f"Citation [{citation.number}] has no source name."
            )

    meta_sentences = find_meta_commentary(text)
    meta_commentary_ok = not meta_sentences

    invalid_citations = list(getattr(answer, "invalid_citations", []) or [])
    cited_numbers = list(getattr(answer, "cited_numbers", []) or [])
    valid_numbers = set(segments)
    unknown_cited = [number for number in cited_numbers if number not in valid_numbers]
    citations_valid = (
        not invalid_citations
        and not unknown_cited
        and not mapping_problems
    )

    insufficient_ok = insufficient == expect_insufficient
    insufficient_has_no_sources = (not insufficient) or not citations

    key_terms = [
        str(term).strip().lower()
        for term in spec.get("expected_key_terms", [])
        if str(term).strip()
    ]
    if expect_insufficient:
        key_term_coverage: float | None = None
    elif not key_terms:
        key_term_coverage = None
    else:
        present = [term for term in key_terms if term in lower_text]
        key_term_coverage = len(present) / len(key_terms)

    sentences = [] if insufficient else split_claim_sentences(text)
    cited_sentences: list[dict[str, Any]] = []
    uncited_sentences: list[str] = []
    for sentence in sentences:
        numbers = _cited_numbers(sentence)
        sentence_words = content_words(_CITATION_RE.sub(" ", sentence))
        if not numbers:
            if len(sentence_words) >= MIN_UNCITED_CONTENT_WORDS:
                uncited_sentences.append(sentence[:240])
            continue
        cited_text = " ".join(
            segments[number].text
            for number in numbers
            if number in segments
        )
        cited_words = content_words(cited_text)
        overlap = (
            len(sentence_words & cited_words) / len(sentence_words)
            if sentence_words
            else 0.0
        )
        cited_sentences.append(
            {
                "sentence": sentence[:240],
                "numbers": numbers,
                "overlap": round(float(overlap), 4),
                "grounded": bool(overlap >= MIN_GROUNDED_OVERLAP),
            }
        )

    grounded_count = sum(1 for item in cited_sentences if item["grounded"])
    grounding_ratio = (
        grounded_count / len(cited_sentences)
        if cited_sentences
        else None
    )

    if insufficient:
        automated_pass = (
            expect_insufficient
            and insufficient_has_no_sources
            and not cited_numbers
            and meta_commentary_ok
        )
        grounding_ok: bool | None = None
        key_terms_ok: bool | None = None
    else:
        key_terms_ok = (
            None
            if key_term_coverage is None
            else bool(key_term_coverage >= 0.5)
        )
        grounding_ok = (
            None
            if grounding_ratio is None
            else bool(grounding_ratio >= GROUNDING_RATIO_THRESHOLD)
        )
        automated_pass = bool(
            not expect_insufficient
            and citations_valid
            and len(cited_numbers) > 0
            and (key_terms_ok is not False)
            and meta_commentary_ok
        )

    sections_present = sorted(
        key
        for key, content in dict(getattr(answer, "sections", {}) or {}).items()
        if isinstance(content, str) and content.strip()
    )

    return {
        "question_id": str(spec.get("id", "")),
        "expect_insufficient": expect_insufficient,
        "insufficient_returned": insufficient,
        "insufficient_correct": insufficient_ok,
        "insufficient_has_no_sources": insufficient_has_no_sources,
        "citations_valid": citations_valid,
        "invalid_citations": invalid_citations,
        "unknown_cited_numbers": unknown_cited,
        "citation_mapping_problems": mapping_problems,
        "cited_numbers": cited_numbers,
        "mapping_ok": not mapping_problems,
        "citation_count": len(citations),
        "cited_source_count": len(cited_numbers),
        "key_term_coverage": (
            None if key_term_coverage is None else round(key_term_coverage, 4)
        ),
        "key_terms_ok": key_terms_ok,
        "cited_sentences": len(cited_sentences),
        "grounded_sentences": grounded_count,
        "grounding_heuristic_ratio": (
            None if grounding_ratio is None else round(grounding_ratio, 4)
        ),
        "grounding_heuristic_ok": grounding_ok,
        "grounding_note": (
            "Word-overlap heuristic only; a reviewer must check the cited "
            "source text for semantic support."
        ),
        "uncited_content_sentences": len(uncited_sentences),
        "uncited_sentence_samples": uncited_sentences[:5],
        "sections_present": sections_present,
        "meta_commentary_sentences": meta_sentences,
        "meta_commentary_ok": meta_commentary_ok,
        "response_length": response_length,
        "automated_pass": automated_pass,
    }


def summarize_manual_review(
    reviews: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize reviewer scores for the seven rubric criteria.

    Each review needs an ``id`` and an integer score from 1 to 5 for every
    criterion in :data:`RUBRIC_CRITERIA`. Missing or invalid scores raise
    ``ValueError`` so an incomplete review cannot be presented as a result.
    """
    if not reviews:
        raise ValueError("At least one review is required.")
    totals: dict[str, list[int]] = {name: [] for name in RUBRIC_CRITERIA}
    ids: list[str] = []
    for position, review in enumerate(reviews):
        if not isinstance(review, Mapping):
            raise ValueError(f"Review {position} must be a mapping.")
        review_id = review.get("id")
        if not isinstance(review_id, str) or not review_id.strip():
            raise ValueError(f"Review {position} needs an id.")
        ids.append(review_id)
        scores = review.get("scores", review)
        if not isinstance(scores, Mapping):
            raise ValueError(f"Review {review_id} needs a scores mapping.")
        for criterion in RUBRIC_CRITERIA:
            value = scores.get(criterion)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not _SCORE_MIN <= value <= _SCORE_MAX
            ):
                raise ValueError(
                    f"Review {review_id} needs an integer 1-5 score for "
                    f"{criterion}."
                )
            totals[criterion].append(value)
    summary: dict[str, Any] = {"review_count": len(ids), "ids": ids}
    criterion_means: dict[str, float] = {}
    for criterion, values in totals.items():
        mean = sum(values) / len(values)
        criterion_means[criterion] = round(mean, 3)
        summary[criterion] = {
            "mean": round(mean, 3),
            "min": min(values),
            "max": max(values),
        }
    summary["overall_mean"] = round(
        sum(criterion_means.values()) / len(criterion_means), 3
    )
    return summary


class _MockAnswerLLM:
    """Fake answer model that cites the first context segment when present."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, prompt: str):
        from langchain_core.messages import AIMessage

        self.calls += 1
        if "<<<CONTEXT_SEGMENT_DATA" not in prompt:
            return AIMessage(
                content=(
                    "The available knowledge base does not contain enough "
                    "information to answer this question accurately."
                )
            )
        return AIMessage(
            content=(
                "## Answer\n\n"
                "This mocked answer cites the first retrieved context "
                "segment [1].\n\n"
                "## Key points\n\n"
                "- Mocked point for pipeline checks only [1].\n"
            )
        )


def run_answer_evaluation(
    pipeline: CloudOpsPipeline,
    questions: Sequence[Mapping[str, Any]],
    *,
    strategy: str = "hybrid",
    top_k: int = DEFAULT_TOP_K,
    response_length: str = "medium",
    sleep_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run the pipeline for each answer question and apply automated checks."""
    if not questions:
        raise ValueError("At least one answer question is required.")
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds must be 0 or greater.")
    results: list[dict[str, Any]] = []
    for spec in questions:
        filters = {"category": spec["category"]} if strategy == "metadata" else None
        started = time.perf_counter()
        result: PipelineResult = pipeline.run(
            spec["question"],
            strategy=strategy,
            top_k=top_k,
            filters=filters,
            response_length=response_length,
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        checks = evaluate_answer(
            spec,
            result.answer,
            result.context,
            response_length=response_length,
        )
        entry = {
            "id": spec["id"],
            "topic": spec["topic"],
            "question": spec["question"],
            "strategy": result.strategy,
            "response_length": result.response_length,
            "answer_text": result.answer.text,
            "insufficient": bool(result.answer.insufficient),
            "citations": [citation.as_dict() for citation in result.citations],
            "context": [
                {
                    "number": segment.number,
                    "chunk_id": segment.chunk_id,
                    "source": segment.source,
                    "title": segment.title,
                    "text": segment.text,
                }
                for segment in result.context.segments
            ],
            "checks": checks,
            "automated_pass": checks["automated_pass"],
            "warnings": list(result.warnings),
            "timings_ms": result.timings_ms,
            "token_usage": result.token_usage,
            "wall_ms": round(wall_ms, 3),
            "provider_token_usage": result.answer.provider_token_usage,
        }
        results.append(entry)
        if sleep_seconds:
            time.sleep(sleep_seconds)
    passed = sum(1 for item in results if item["automated_pass"])
    answerable = [item for item in results if not item["checks"]["expect_insufficient"]]
    out_of_kb = [item for item in results if item["checks"]["expect_insufficient"]]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rubric_version": ANSWER_RUBRIC_VERSION,
        "strategy": strategy,
        "top_k": top_k,
        "response_length": response_length,
        "question_count": len(results),
        "automated_pass_count": passed,
        "automated_fail_count": len(results) - passed,
        "answerable_count": len(answerable),
        "answerable_automated_pass": sum(
            1 for item in answerable if item["automated_pass"]
        ),
        "out_of_kb_count": len(out_of_kb),
        "out_of_kb_insufficient_count": sum(
            1 for item in out_of_kb if item["insufficient"]
        ),
        "results": results,
    }


def format_summary(report: Mapping[str, Any]) -> str:
    """Return a plain-text table of automated answer checks."""
    lines = [
        f"Answer evaluation - {report.get('question_count', 0)} questions, "
        f"strategy={report.get('strategy', '')}, "
        f"response_length={report.get('response_length', '')}",
        f"Automated pass: {report.get('automated_pass_count', 0)}/"
        f"{report.get('question_count', 0)}",
        "",
        f"{'ID':<4} {'Topic':<22} {'Insuff':>7} {'Expect':>7} {'Cites':>5} "
        f"{'Ground':>7} {'KeyTerm':>7} {'Pass':>5}",
    ]
    for item in report.get("results", []):
        checks = item["checks"]
        grounding = checks.get("grounding_heuristic_ratio")
        coverage = checks.get("key_term_coverage")
        lines.append(
            f"{item['id']:<4} {item['topic'][:22]:<22} "
            f"{str(checks['insufficient_returned']):>7} "
            f"{str(checks['expect_insufficient']):>7} "
            f"{checks['cited_source_count']:>5} "
            f"{('n/a' if grounding is None else f'{grounding:.2f}'):>7} "
            f"{('n/a' if coverage is None else f'{coverage:.2f}'):>7} "
            f"{str(item['automated_pass']):>5}"
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate answer quality with automated checks."
    )
    parser.add_argument("--mode", choices=("real", "mock"), default="mock")
    parser.add_argument("--questions", default=str(DEFAULT_ANSWER_QUESTIONS_PATH))
    parser.add_argument("--chunks", default=str(DEFAULT_OUTPUT_FILE))
    parser.add_argument("--index-dir", default=str(INDEX_DIR))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--vectorstore-dir", default=str(VECTORSTORE_DIR))
    parser.add_argument(
        "--strategy",
        choices=RETRIEVAL_STRATEGIES,
        default="hybrid",
    )
    parser.add_argument("--response-length", choices=RESPONSE_LENGTHS, default="medium")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--reviews",
        default="",
        help="Optional JSON file with reviewer scores to include a summary.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        dataset = load_answer_dataset(args.questions)
        load_chunks(args.chunks)
        questions = list(dataset["questions"])
        if args.limit < 0:
            raise ValueError("limit must be 0 or greater.")
        if args.limit:
            questions = questions[: args.limit]
        if args.mode == "mock":
            pipeline = CloudOpsPipeline(
                embeddings=DeterministicHashEmbeddings(),
                llm=_MockAnswerLLM(),
                chunks_path=args.chunks,
                index_dir=args.index_dir,
                collection_name=args.collection,
                vectorstore_dir=args.vectorstore_dir,
            )
            embeddings_description = "mock: deterministic hash embeddings"
            generation_description = "mock: _MockAnswerLLM"
        else:
            pipeline = CloudOpsPipeline(
                chunks_path=args.chunks,
                index_dir=args.index_dir,
                collection_name=args.collection,
                vectorstore_dir=args.vectorstore_dir,
            )
            embeddings_description = "real: Gemini embedding service"
            generation_description = "real: Gemini answer model"
        measured = run_answer_evaluation(
            pipeline,
            questions,
            strategy=args.strategy,
            top_k=args.top_k,
            response_length=args.response_length,
            sleep_seconds=args.sleep,
        )
        manual = None
        if args.reviews:
            review_data = json.loads(
                Path(args.reviews).read_text(encoding="utf-8")
            )
            reviews = (
                review_data.get("reviews")
                if isinstance(review_data, Mapping)
                else review_data
            )
            manual = summarize_manual_review(reviews)
    except (ValueError, OSError, RuntimeError, PipelineError) as exc:
        safe = redact_secrets(str(exc)).strip() or type(exc).__name__
        print(f"Answer evaluation failed: {safe}", file=sys.stderr)
        return 1
    report = {
        "mode": args.mode,
        "embeddings": embeddings_description,
        "generation": generation_description,
        **measured,
        "manual_review": manual,
        "rubric": HUMAN_RUBRIC,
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
    "ANSWER_RUBRIC_VERSION",
    "DEFAULT_ANSWER_QUESTIONS_PATH",
    "GROUNDING_RATIO_THRESHOLD",
    "HUMAN_RUBRIC",
    "RUBRIC_CRITERIA",
    "content_words",
    "evaluate_answer",
    "format_summary",
    "load_answer_dataset",
    "main",
    "run_answer_evaluation",
    "split_claim_sentences",
    "summarize_manual_review",
]
