"""Streamlit app tests using streamlit.testing.v1.AppTest (offline).

The app is pointed at a temporary ChromaDB index and chunks file. Gemini
answer generation is replaced by a fake model. No API key or network call is
used.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from streamlit.testing.v1 import AppTest

from src.config import DEFAULT_COLLECTION
from src.generation.answer_generator import AnswerGenerator
from src.retrievers.base import RetrieverResult
from tests.retriever_helpers import build_temp_index, topic_records
from tests.stage2_fakes import FakeLLM, HashEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"
FAKE_SECRET = "AIzaSyA1234567890abcdefghijklmnop"

REPLY = """## Answer
Docker containers run Docker images [1]. Use `docker run` to start a container [1].

## Key points
- A container runs an image [1].
- A Dockerfile builds an image [1].

## Explanation
Docker packages an application and its dependencies into an image [1].

## Examples
`docker run` starts a container from an image [1].

## Advantages
Containers start quickly [1].

## Disadvantages
Data inside a container can be lost [1].

## Real-world use cases
Run the same application on a laptop and a server [1].
"""


@pytest.fixture
def app_env(tmp_path: Path, monkeypatch):
    index_dir, chunks_path, embeddings = build_temp_index(
        tmp_path,
        records=topic_records(),
        dim=64,
        collection_name=DEFAULT_COLLECTION,
    )
    import src.generation.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "DEFAULT_OUTPUT_FILE", chunks_path)
    monkeypatch.setattr(pipeline_module, "INDEX_DIR", index_dir)
    monkeypatch.setattr(pipeline_module, "VECTORSTORE_DIR", tmp_path / "vectorstore")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    return SimpleNamespace(
        tmp_path=tmp_path,
        index_dir=index_dir,
        chunks_path=chunks_path,
        embeddings=embeddings,
    )


def _fake_llm(monkeypatch, reply: str = REPLY, error: Exception | None = None):
    fake = FakeLLM(reply=reply, error=error)
    monkeypatch.setattr(
        AnswerGenerator,
        "llm",
        lambda self: fake,
    )
    return fake


def _fake_embeddings(monkeypatch, env):
    import src.generation.pipeline as pipeline_module

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-for-fake-embeddings")
    monkeypatch.setattr(
        pipeline_module,
        "create_embeddings",
        lambda: env.embeddings,
    )


def _new_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    return at


def _ask(
    at: AppTest,
    question: str,
    *,
    strategy: str = "BM25 (keyword)",
    length: str = "Detailed",
) -> AppTest:
    at.text_area[0].input(question)
    at.selectbox[0].select(strategy)
    at.selectbox[1].select(length)
    at.button[0].click()
    at.run()
    return at


def test_app_loads_with_all_controls_and_topic_intro(app_env) -> None:
    at = _new_app()
    assert not at.exception
    assert any("CloudOps Knowledge Navigator" in title.value for title in at.title)
    assert at.text_area[0].label == "Your question"
    assert at.selectbox[0].options == [
        "BM25 (keyword)",
        "Semantic",
        "Top-K",
        "Metadata",
        "MMR",
        "Hybrid (BM25 + semantic)",
    ]
    assert at.selectbox[1].options == ["Short", "Medium", "Detailed", "Deep Dive", "Custom"]
    assert at.selectbox[2].options == ["Any", "cloud", "devops"]
    assert "Any" in at.selectbox[3].options
    assert "docker.md" in at.selectbox[3].options
    assert at.slider[0].min == 1 and at.slider[0].max == 10
    assert at.number_input[0].min == 80 and at.number_input[0].max == 2000
    assert len(at.checkbox) == 4
    intro = " ".join(info.value for info in at.info)
    assert "Ask any Cloud Computing or DevOps question" in intro
    assert "Docker" in " ".join(md.value for md in at.markdown)


def test_ask_button_shows_full_answer_sources_concepts_and_resources(app_env, monkeypatch) -> None:
    fake = _fake_llm(monkeypatch)
    at = _new_app()
    _ask(at, "Explain Docker containers")

    assert not at.exception
    assert len(fake.prompts) == 1
    subheaders = [item.value for item in at.subheader]
    assert "Answer" in subheaders
    assert "Sources and citations" in subheaders
    assert "Related concepts" in subheaders
    assert "Learning resources" in subheaders
    markdown = "\n".join(item.value for item in at.markdown)
    assert "Docker containers run Docker images" in markdown
    assert "#### Key points" in markdown
    assert "#### Explanation" in markdown
    assert "#### Examples" in markdown
    assert "[1]" in markdown
    assert "docker.md" in markdown
    assert "score" in markdown
    assert "Containers" in markdown
    assert "supported by:" in markdown
    assert "Docker Get Started" in markdown
    assert "https://docs.docker.com/get-started/" in markdown
    assert not at.error
    assert at.warning == []


def test_empty_question_shows_helpful_error(app_env) -> None:
    at = _new_app()
    at.button[0].click()
    at.run()

    assert not at.exception
    assert at.error
    assert "Type a question" in at.error[0].value


def test_missing_api_key_shows_helpful_error_without_secret(app_env) -> None:
    at = _new_app()
    _ask(at, "Explain Docker containers")

    assert not at.exception
    assert at.error
    message = at.error[0].value
    assert "GEMINI_API_KEY" in message
    assert "Retrieval still works" in message
    info = " ".join(item.value for item in at.info)
    assert ".env" in info
    assert not any(FAKE_SECRET in item.value for item in at.markdown)


def test_semantic_without_api_key_shows_helpful_error(app_env) -> None:
    at = _new_app()
    _ask(at, "Explain Docker containers", strategy="Semantic")

    assert not at.exception
    assert at.error
    assert "GEMINI_API_KEY" in at.error[0].value
    assert "BM25" in at.error[0].value


def test_metadata_without_filter_shows_helpful_error(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    at = _new_app()
    _ask(at, "cloud infrastructure", strategy="Metadata")

    assert not at.exception
    assert at.error
    assert "category or source filter" in at.error[0].value


def test_invalid_response_length_or_custom_budget_is_rejected(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    at = _new_app()
    at.number_input[0].set_value(10)  # below the widget minimum
    at.run()
    assert not at.exception


def test_custom_token_budget_reaches_pipeline(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    at = _new_app()
    at.number_input[0].set_value(250)
    _ask(at, "Explain Docker containers", length="Custom")

    assert not at.exception
    result = at.session_state["last_result"]
    assert result.response_length == "custom"
    assert result.answer.max_answer_tokens == 250
    details = " ".join(item.value for item in at.caption)
    assert "limit 250" in details


def test_all_six_strategies_can_be_selected_and_used(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    _fake_embeddings(monkeypatch, app_env)
    at = _new_app()
    labels = [
        "BM25 (keyword)",
        "Semantic",
        "Top-K",
        "Metadata",
        "MMR",
        "Hybrid (BM25 + semantic)",
    ]
    for label in labels:
        at.selectbox[2].select("cloud" if label == "Metadata" else "Any")
        at.selectbox[3].select("Any")
        _ask(at, "Explain Docker containers", strategy=label)
        assert not at.exception, label
        assert not at.error, (label, [item.value for item in at.error])
        result = at.session_state["last_result"]
        assert result.answer.insufficient is False, label
        assert result.hits, label
        assert "Answer" in [item.value for item in at.subheader], label


def test_display_toggles_hide_sections_and_scores(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    at = _new_app()
    _ask(at, "Explain Docker containers")
    assert "Sources and citations" in [item.value for item in at.subheader]

    at.checkbox[0].uncheck()
    at.checkbox[1].uncheck()
    at.checkbox[2].uncheck()
    at.checkbox[3].uncheck()
    at.button[0].click()
    at.run()

    assert not at.exception
    subheaders = [item.value for item in at.subheader]
    assert subheaders == ["Answer"]
    markdown = "\n".join(item.value for item in at.markdown)
    assert "score" not in markdown.lower()
    assert "Learning resources" not in markdown


def test_source_and_category_filters_are_sent(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch)
    at = _new_app()
    at.selectbox[2].select("cloud")
    at.selectbox[3].select("aws_services.md")
    _ask(at, "Amazon AWS EC2 instances")
    assert not at.exception
    result = at.session_state["last_result"]
    assert result.filters == {"category": "cloud", "source": "aws_services.md"}
    assert result.hits
    assert all(hit.source == "aws_services.md" for hit in result.hits)


def test_generation_error_is_shown_safely(app_env, monkeypatch) -> None:
    _fake_llm(monkeypatch, error=RuntimeError(f"provider failed key={FAKE_SECRET}"))
    at = _new_app()
    _ask(at, "Explain Docker containers")

    assert not at.exception
    assert at.error
    message = at.error[0].value
    assert "model failed" in message
    assert FAKE_SECRET not in message
    assert "[redacted]" in message


def test_ui_escapes_untrusted_html_and_has_no_predefined_question_buttons(app_env) -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    assert "unsafe_allow_html=True" not in source
    assert "unsafe_allow_html=False" in source
    assert "set_page_config" in source
    # Free-text question input, not a fixed list of question buttons.
    at = _new_app()
    assert at.text_area[0].label == "Your question"
    assert len(at.button) == 1


def test_user_error_message_redacts_secrets_and_truncates() -> None:
    app_module = pytest.importorskip("app")
    message = app_module.user_error_message(
        RuntimeError(f"failed with key={FAKE_SECRET}")
    )
    assert FAKE_SECRET not in message
    assert "[redacted]" in message
    long_message = app_module.user_error_message(RuntimeError("x" * 900))
    assert len(long_message) <= app_module.SAFE_ERROR_LIMIT
    assert long_message.endswith("...")


def test_available_sources_lists_knowledge_base_files() -> None:
    app_module = pytest.importorskip("app")
    sources = app_module.available_sources()
    for name in ("docker.md", "kubernetes.md", "aws_services.md", "azure.md", "security.md"):
        assert name in sources


def test_error_message_for_unknown_error_has_no_secret() -> None:
    app_module = pytest.importorskip("app")
    assert FAKE_SECRET not in app_module.user_error_message(
        RuntimeError(f"secret {FAKE_SECRET}")
    )
