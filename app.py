"""CloudOps Knowledge Navigator - Streamlit user interface (Week 2 Day 5).

Run the application locally:

    streamlit run app.py

The page offers a free-text question box, all six retrieval strategies, five
response-depth options (including Custom), Top-K, optional category and source
filters, and display toggles. It calls the Day 5 pipeline in
:mod:`src.generation.pipeline`; no retrieval logic is implemented in this
file. Model output and retrieved text are rendered as Markdown with raw HTML
disabled. Only resources from the validated static catalogue are linked.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import streamlit as st

from src.common import MissingAPIKeyError, PipelineError
from src.config import DATA_DIR
from src.generation.answer_generator import GenerationError
from src.generation.pipeline import CloudOpsPipeline, PipelineResult
from src.generation.token_manager import (
    DEFAULT_CUSTOM_TOKENS,
    MAX_CUSTOM_TOKENS,
    MIN_CUSTOM_TOKENS,
    SECTION_LABELS,
    SECTION_ORDER,
)
from src.logging_utils import redact_secrets
from src.recommendations.resource_catalogue import validate_resource_url
from src.retrievers.base import RetrieverError

logger = logging.getLogger(__name__)

STRATEGY_LABELS: dict[str, str] = {
    "bm25": "BM25 (keyword)",
    "semantic": "Semantic",
    "topk": "Top-K",
    "metadata": "Metadata",
    "mmr": "MMR",
    "hybrid": "Hybrid (BM25 + semantic)",
}
STRATEGY_BY_LABEL: dict[str, str] = {
    label: key for key, label in STRATEGY_LABELS.items()
}

RESPONSE_LENGTH_OPTIONS: dict[str, str] = {
    "short": "Short",
    "medium": "Medium",
    "detailed": "Detailed",
    "deep_dive": "Deep Dive",
    "custom": "Custom",
}
RESPONSE_LENGTH_BY_LABEL: dict[str, str] = {
    label: key for key, label in RESPONSE_LENGTH_OPTIONS.items()
}

CATEGORY_OPTIONS: tuple[str, ...] = ("Any", "cloud", "devops")
TOP_K_DEFAULT = 4
MAX_TOP_K_UI = 10

SUPPORTED_TOPICS = (
    "Cloud Computing",
    "AWS",
    "Azure",
    "Google Cloud",
    "Linux",
    "Networking",
    "Docker",
    "Kubernetes",
    "Git and GitHub",
    "Jenkins",
    "CI/CD",
    "Terraform",
    "Monitoring",
    "Security",
)

SAFE_ERROR_LIMIT = 500

_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_MARKDOWN_REF_DEF_RE = re.compile(
    r"(?m)^[ \t]*\[([^\]]+)\]:[ \t]*(?:<[^>\n]*>|\S+)"
    r"(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\)))?[ \t]*$"
)
_AUTOLINK_RE = re.compile(r"<((?:https?|ftp)://[^>\s]+)>", re.I)
_BARE_URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+", re.I)
_WWW_URL_RE = re.compile(r"(?<![/\w])www\.[^\s<>()\[\]\"']+", re.I)


def _link_destination(raw: str) -> str:
    """Return the URL part of a Markdown link destination."""
    value = raw.strip()
    if value.startswith("<") and ">" in value:
        return value[1 : value.index(">")].strip()
    parts = value.split()
    return parts[0] if parts else ""


def safe_answer_markdown(text: str) -> str:
    """Neutralise images and unapproved links in model-written Markdown.

    Raw HTML is already disabled with ``unsafe_allow_html=False``. This
    helper also removes Markdown image loads, reference definitions,
    autolinks and bare URLs that are not approved. A Markdown link is kept
    only when its URL passes the static HTTPS catalogue validator. All other
    links show as plain label text.
    """
    if not isinstance(text, str):
        return ""
    value = _MARKDOWN_REF_DEF_RE.sub(r"\1", text)
    value = _MARKDOWN_IMAGE_RE.sub(r"\1", value)

    def replace_link(match: re.Match[str]) -> str:
        label, destination = match.group(1), match.group(2)
        try:
            validated = validate_resource_url(_link_destination(destination))
        except ValueError:
            return label
        return f"[{label}]({validated})"

    value = _MARKDOWN_LINK_RE.sub(replace_link, value)

    def replace_autolink(match: re.Match[str]) -> str:
        try:
            return validate_resource_url(match.group(1))
        except ValueError:
            return "[link removed]"

    value = _AUTOLINK_RE.sub(replace_autolink, value)

    def replace_bare_url(match: re.Match[str]) -> str:
        url = match.group(0)
        candidate = url.rstrip(".,;:!?")
        try:
            validate_resource_url(candidate)
        except ValueError:
            return "[link removed]"
        return url

    value = _BARE_URL_RE.sub(replace_bare_url, value)

    def replace_www_url(match: re.Match[str]) -> str:
        url = match.group(0)
        candidate = url.rstrip(".,;:!?")
        try:
            validated = validate_resource_url("https://" + candidate)
        except ValueError:
            return "[link removed]"
        return validated + url[len(candidate):]

    return _WWW_URL_RE.sub(replace_www_url, value)


def available_sources(limit: int = 100) -> list[str]:
    """Return source file names from the local knowledge base folder."""
    try:
        names = sorted(
            path.name
            for path in DATA_DIR.rglob("*.md")
            if path.is_file()
        )
    except OSError:
        names = []
    return names[:limit]


def user_error_message(exc: BaseException) -> str:
    """Return a safe, secret-free message for the user interface."""
    message = redact_secrets(str(exc)).strip()
    if not message:
        message = type(exc).__name__
    if len(message) > SAFE_ERROR_LIMIT:
        message = message[: SAFE_ERROR_LIMIT - 3].rstrip() + "..."
    return message


def _get_pipeline() -> CloudOpsPipeline:
    pipeline = st.session_state.get("cloudops_pipeline")
    if pipeline is None:
        pipeline = CloudOpsPipeline()
        st.session_state["cloudops_pipeline"] = pipeline
    return pipeline


def _ordered_sections(result: PipelineResult) -> list[tuple[str, str, str]]:
    """Return ``(title, content, key)`` in a stable reading order."""
    answer = result.answer
    order = {key: index for index, key in enumerate(SECTION_ORDER)}
    items = [
        (key, content)
        for key, content in answer.sections.items()
        if key != "answer" and content.strip()
    ]
    items.sort(key=lambda item: (order.get(item[0], 999), item[0]))
    rendered: list[tuple[str, str, str]] = []
    for key, content in items:
        title = SECTION_LABELS.get(
            key,
            answer.section_titles.get(key, key.replace("_", " ").title()),
        )
        rendered.append((title, content, key))
    return rendered


def render_answer(result: PipelineResult, *, show_scores: bool) -> None:
    """Render the main answer and its supported sections."""
    answer = result.answer
    st.subheader("Answer")
    if answer.insufficient:
        st.warning(answer.text)
        if result.reason:
            st.caption(f"Retrieval note: {result.reason}")
        return

    st.markdown(
        safe_answer_markdown(answer.main_answer or answer.text),
        unsafe_allow_html=False,
    )
    for title, content, key in _ordered_sections(result):
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.markdown(safe_answer_markdown(content), unsafe_allow_html=False)
    if show_scores and answer.cited_numbers:
        cited = ", ".join(f"[{number}]" for number in answer.cited_numbers)
        st.caption(f"Citations used in the answer: {cited}")


def render_sources(result: PipelineResult, *, show_scores: bool) -> None:
    """Render sources and citations from the real context segments."""
    st.subheader("Sources and citations")
    if not result.citations:
        st.caption("No sources were used for this answer.")
        return
    segments_by_number = {
        segment.number: segment for segment in result.context.segments
    }
    for citation in result.citations:
        status = "cited in the answer" if citation.cited else "context source, not cited"
        line = f"**[{citation.number}] {citation.source or 'unknown source'}**"
        if citation.title:
            line += f" — {citation.title}"
        if citation.heading_path:
            line += f" — {citation.heading_path}"
        line += f" — {status}"
        if show_scores:
            score_text = f"score {citation.score:.3f}"
            if citation.original_score is not None:
                score_text += f" (original score {citation.original_score:.3f})"
            if citation.strategy:
                score_text += f", strategy {citation.strategy}"
            line += f" — {score_text}"
        st.markdown(safe_answer_markdown(line), unsafe_allow_html=False)
        segment = segments_by_number.get(citation.number)
        if segment is not None:
            label = "View retrieved text (plain text)"
            if segment.truncated:
                label += " - shortened to fit the token budget"
            with st.expander(label):
                st.text(segment.text)
                if segment.flags:
                    st.caption(
                        "Possible prompt-injection wording detected. The text "
                        "is kept isolated as data."
                    )


def render_related_concepts(result: PipelineResult) -> None:
    """Render related concepts supported by the knowledge base."""
    st.subheader("Related concepts")
    if not result.related_concepts:
        st.caption(
            "No related concepts are supported by the knowledge base for this "
            "question."
        )
        return
    for concept in result.related_concepts:
        line = f"- **{concept.name}**"
        if concept.description:
            line += f": {concept.description}"
        if concept.evidence:
            line += f" (supported by: {', '.join(concept.evidence)})"
        st.markdown(safe_answer_markdown(line), unsafe_allow_html=False)


def render_learning_resources(result: PipelineResult) -> None:
    """Render verified learning resources from the static catalogue."""
    st.subheader("Learning resources")
    if not result.learning_resources:
        st.caption(
            "No learning resources are listed for this question in the "
            "resource catalogue."
        )
        return
    for resource in result.learning_resources:
        st.markdown(
            f"- **[{resource.name}]({resource.url})** — "
            f"{resource.technology}, {resource.level}. {resource.description}",
            unsafe_allow_html=False,
        )


def render_pipeline_details(result: PipelineResult) -> None:
    """Show timings and token estimates for the run."""
    with st.expander("Pipeline details"):
        st.caption(
            f"Strategy: {result.strategy} · Response length: "
            f"{result.answer.response_label} · Local reranking: "
            f"{'yes' if result.reranked else 'no'} · Partial retrieval: "
            f"{'yes' if result.partial else 'no'}"
        )
        columns = st.columns(5)
        for column, (name, value) in zip(
            columns,
            (
                ("Retrieval", result.timings.get("retrieval", 0.0)),
                ("Reranking", result.timings.get("rerank", 0.0)),
                ("Context", result.timings.get("context", 0.0)),
                ("Generation", result.timings.get("generation", 0.0)),
                ("Total", result.timings.get("total", 0.0)),
            ),
        ):
            column.metric(name, f"{value * 1000:.1f} ms")
        usage = result.token_usage
        st.caption(
            f"Context segments: {len(result.context.segments)} · "
            f"Context tokens (estimated): {usage['context_tokens']} · "
            f"Prompt tokens (estimated): {usage['prompt_tokens_estimate']} · "
            f"Answer tokens (estimated): {usage['answer_tokens_estimate']} / "
            f"limit {usage['max_answer_tokens']}"
        )
        if usage["provider_token_usage"]:
            st.caption(f"Provider token usage: {usage['provider_token_usage']}")
        st.caption(
            "Token counts are deterministic estimates. Retrieval latency "
            "includes the question embedding call when the strategy needs one."
        )


def render_result(
    result: PipelineResult,
    *,
    show_sources: bool,
    show_scores: bool,
    show_concepts: bool,
    show_resources: bool,
) -> None:
    """Render one complete pipeline result."""
    for warning in result.warnings:
        st.warning(warning)
    render_answer(result, show_scores=show_scores)
    st.divider()
    if show_sources:
        render_sources(result, show_scores=show_scores)
        st.divider()
    if show_concepts:
        render_related_concepts(result)
        st.divider()
    if show_resources:
        render_learning_resources(result)
        st.divider()
    render_pipeline_details(result)


def render_intro() -> None:
    """Show a short introduction before the first question."""
    st.info(
        "Ask any Cloud Computing or DevOps question. The assistant answers "
        "only from the local knowledge base and shows the sources it used."
    )
    st.markdown(
        "**Topics covered by the local knowledge base:** "
        + ", ".join(SUPPORTED_TOPICS)
        + "."
    )
    st.caption(
        "Choose a retrieval strategy and a response length in the sidebar. "
        "BM25 and metadata retrieval work without a Gemini API key. Semantic, "
        "Top-K, MMR and Hybrid need a key for the question embedding, and "
        "answer generation needs a key too."
    )


def main() -> None:
    """Build and run the Streamlit page."""
    st.set_page_config(
        page_title="CloudOps Knowledge Navigator",
        page_icon=":material/cloud:",
        layout="wide",
    )
    st.title("CloudOps Knowledge Navigator")
    st.caption(
        "Grounded answers about Cloud Computing and DevOps, with sources and "
        "learning resources."
    )

    source_options = ["Any", *available_sources()]

    with st.sidebar:
        st.header("Question settings")
        with st.form("question_form"):
            question = st.text_area(
                "Your question",
                height=110,
                placeholder="For example: Explain how Docker containers work",
                key="question",
            )
            strategy_label = st.selectbox(
                "Retrieval strategy",
                list(STRATEGY_LABELS.values()),
                index=list(STRATEGY_LABELS.values()).index(
                    STRATEGY_LABELS["hybrid"]
                ),
                key="strategy_label",
                help=(
                    "All six Week 2 strategies are available. Metadata needs a "
                    "category or source filter below."
                ),
            )
            response_label = st.selectbox(
                "Response length",
                list(RESPONSE_LENGTH_OPTIONS.values()),
                index=list(RESPONSE_LENGTH_OPTIONS.values()).index("Detailed"),
                key="response_label",
                help="Controls answer depth and answer/context token budgets.",
            )
            custom_tokens = st.number_input(
                "Custom token budget (only for Response length = Custom)",
                min_value=MIN_CUSTOM_TOKENS,
                max_value=MAX_CUSTOM_TOKENS,
                value=DEFAULT_CUSTOM_TOKENS,
                step=50,
                key="custom_tokens",
                help=(
                    f"Allowed range: {MIN_CUSTOM_TOKENS}-{MAX_CUSTOM_TOKENS} "
                    "tokens."
                ),
            )
            top_k = st.slider(
                "Top-K (number of chunks to retrieve)",
                min_value=1,
                max_value=MAX_TOP_K_UI,
                value=TOP_K_DEFAULT,
                key="top_k",
            )
            category_choice = st.selectbox(
                "Category filter (optional)",
                list(CATEGORY_OPTIONS),
                index=0,
                key="category_filter",
            )
            source_choice = st.selectbox(
                "Source filter (optional)",
                source_options,
                index=0,
                key="source_filter",
            )
            st.markdown("**Display options**")
            show_sources = st.checkbox(
                "Show retrieval sources and citations",
                value=True,
                key="show_sources",
            )
            show_scores = st.checkbox(
                "Show relevance scores",
                value=True,
                key="show_scores",
            )
            show_concepts = st.checkbox(
                "Show related concepts",
                value=True,
                key="show_concepts",
            )
            show_resources = st.checkbox(
                "Show learning resources",
                value=True,
                key="show_resources",
            )
            submitted = st.form_submit_button("Get answer", type="primary")
            st.caption(
                "Local reranking is applied automatically to Semantic, Top-K, "
                "MMR and Hybrid results."
            )

    if submitted:
        if "last_result" in st.session_state:
            del st.session_state["last_result"]
        if "last_error" in st.session_state:
            del st.session_state["last_error"]
        if not isinstance(question, str) or not question.strip():
            st.session_state["last_error"] = (
                "Type a question about Cloud Computing or DevOps first."
            )
        else:
            strategy = STRATEGY_BY_LABEL.get(strategy_label, "hybrid")
            response_length = RESPONSE_LENGTH_BY_LABEL.get(
                response_label, "detailed"
            )
            category = None if category_choice == "Any" else category_choice
            source = None if source_choice == "Any" else source_choice
            try:
                with st.spinner("Searching the knowledge base and writing the answer..."):
                    result = _get_pipeline().run(
                        question,
                        strategy=strategy,
                        top_k=int(top_k),
                        category=category,
                        source=source,
                        response_length=response_length,
                        custom_tokens=(
                            int(custom_tokens)
                            if response_length == "custom"
                            else None
                        ),
                    )
            except MissingAPIKeyError as exc:
                st.session_state["last_error"] = user_error_message(exc)
            except ValueError as exc:
                st.session_state["last_error"] = user_error_message(exc)
            except (RetrieverError, GenerationError, PipelineError) as exc:
                message = user_error_message(exc)
                logger.warning(
                    "Pipeline error shown to the user (%s): %s",
                    type(exc).__name__,
                    message,
                )
                st.session_state["last_error"] = message
            except Exception as exc:  # never crash the page or leak details
                safe = redact_secrets(str(exc)).strip()[:300]
                logger.warning(
                    "Unexpected UI error (%s): %s",
                    type(exc).__name__,
                    safe,
                )
                st.session_state["last_error"] = (
                    "Something went wrong while answering. Check the local "
                    "index and the Gemini API key, then try again."
                )
            else:
                st.session_state["last_result"] = result

    error = st.session_state.get("last_error")
    result = st.session_state.get("last_result")
    if error:
        st.error(error)
        if "GEMINI_API_KEY" in error or "API key" in error:
            st.info(
                "Add GEMINI_API_KEY to your .env file. BM25 and metadata "
                "retrieval still work without a key, but answer generation "
                "needs one."
            )
    elif result is not None:
        render_result(
            result,
            show_sources=bool(show_sources),
            show_scores=bool(show_scores),
            show_concepts=bool(show_concepts),
            show_resources=bool(show_resources),
        )
    else:
        render_intro()


if __name__ == "__main__":
    main()
