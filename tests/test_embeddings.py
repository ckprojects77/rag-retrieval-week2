"""Offline tests for the Stage 2 embedding service. No Gemini call is made."""

from __future__ import annotations

import pytest

from src.common import (
    MissingAPIKeyError,
    QuotaExhaustedError,
    RateLimitError,
)
from src.config import BatchedEmbeddings
from src.embeddings import (
    DEFAULT_EMBEDDING_DIMENSION,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingService,
    create_embeddings,
    is_transient_error,
    resolve_embedding_model,
)


class StubEmbeddings:
    """Small embeddings stand-in with scripted results and errors."""

    def __init__(self, dim: int = 4, error: Exception | None = None) -> None:
        self.dim = dim
        self.error = error
        self.failures_left = 0
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.return_value = None

    def _vector(self, text: str) -> list[float]:
        if self.return_value is not None:
            return self.return_value
        return [float((index + 1) % 3) + len(text) / 100.0 for index in range(self.dim)]

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        if self.error is not None and self.failures_left != 0:
            self.failures_left -= 1
            raise self.error
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        if self.error is not None and self.failures_left != 0:
            self.failures_left -= 1
            raise self.error
        return self._vector(text)


class SleepRecorder:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(round(float(seconds), 4))


class FixedRng:
    """Return one fixed random value so jitter is predictable in tests."""

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def uniform(self, low: float, high: float) -> float:
        return self.value * (high - low) + low


def make_service(inner=None, **kwargs) -> EmbeddingService:
    return EmbeddingService(
        inner or StubEmbeddings(),
        expected_dimension=kwargs.pop("expected_dimension", 4),
        cache_size=kwargs.pop("cache_size", 16),
        base_delay=kwargs.pop("base_delay", 1.0),
        max_delay=kwargs.pop("max_delay", 2.0),
        jitter=kwargs.pop("jitter", 0.25),
        rng=kwargs.pop("rng", FixedRng(1.0)),
        sleep=kwargs.pop("sleep", SleepRecorder()),
        **kwargs,
    )


# -- model and defaults -----------------------------------------------------


def test_default_embedding_model_and_dimension(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)

    assert resolve_embedding_model() == "models/gemini-embedding-001"
    assert DEFAULT_EMBEDDING_DIMENSION == 3072


def test_embedding_model_comes_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "models/custom-embedding")

    assert resolve_embedding_model() == "models/custom-embedding"


def test_empty_embedding_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="model name"):
        resolve_embedding_model("   ")


def test_create_embeddings_uses_gemini_wrapper_and_3072_dimension(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)

    service = create_embeddings()

    assert isinstance(service.inner, BatchedEmbeddings)
    assert service.model == "models/gemini-embedding-001"
    assert service.expected_dimension == 3072


def test_create_embeddings_with_injected_inner_skips_gemini(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    inner = StubEmbeddings(dim=4)

    service = create_embeddings(inner=inner, expected_dimension=4)

    assert service.inner is inner
    assert service.expected_dimension == 4


def test_create_embeddings_without_key_is_reported(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        create_embeddings()


# -- caching ----------------------------------------------------------------


def test_query_is_embedded_once_and_then_cached() -> None:
    inner = StubEmbeddings()
    service = make_service(inner)

    first = service.embed_query("What is a Kubernetes pod?")
    second = service.embed_query("What is a Kubernetes pod?")

    assert first == second
    assert inner.query_calls == ["What is a Kubernetes pod?"]
    assert service.cache_hits == 1
    assert service.request_count == 1


def test_documents_are_sent_once_and_reused() -> None:
    inner = StubEmbeddings()
    service = make_service(inner)

    first = service.embed_documents(["docker run", "kubectl get pods", "docker run"])
    second = service.embed_documents(["kubectl get pods"])

    assert len(inner.document_calls) == 1
    assert inner.document_calls[0] == ["docker run", "kubectl get pods"]
    assert first[0] == first[2]
    assert second[0] == first[1]
    assert service.request_count == 1


def test_query_and_document_cache_are_shared() -> None:
    inner = StubEmbeddings()
    service = make_service(inner)

    document_vector = service.embed_documents(["shared text"])[0]
    query_vector = service.embed_query("shared text")

    assert query_vector == document_vector
    assert inner.query_calls == []


def test_cache_size_is_bounded() -> None:
    inner = StubEmbeddings()
    service = make_service(inner, cache_size=2)

    service.embed_documents(["a1", "b2"])
    service.embed_query("c3")
    service.embed_query("a1")

    assert service.cache_entries == 2
    assert inner.document_calls == [["a1", "b2"]]
    assert inner.query_calls == ["c3", "a1"]


def test_zero_cache_size_disables_storage() -> None:
    inner = StubEmbeddings()
    service = make_service(inner, cache_size=0)

    service.embed_query("same")
    service.embed_query("same")

    assert inner.query_calls == ["same", "same"]
    assert service.cache_entries == 0


def test_empty_document_list_needs_no_provider_call() -> None:
    inner = StubEmbeddings()
    service = make_service(inner)

    assert service.embed_documents([]) == []
    assert inner.document_calls == []


# -- input validation -------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(bad: str) -> None:
    service = make_service()

    with pytest.raises(ValueError, match="empty"):
        service.embed_query(bad)


def test_single_string_is_not_a_document_list() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="list of texts"):
        service.embed_documents("docker run")


def test_non_text_document_is_rejected() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="position 1"):
        service.embed_documents(["ok", 123])


def test_too_long_text_is_rejected() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="too long"):
        service.embed_query("x" * 32_001)


def test_invalid_service_settings_are_rejected() -> None:
    with pytest.raises(TypeError):
        EmbeddingService(object())
    with pytest.raises(ValueError):
        make_service(cache_size=-1)
    with pytest.raises(ValueError):
        make_service(max_retries=0)
    with pytest.raises(ValueError):
        make_service(jitter=1.5)
    with pytest.raises(ValueError):
        make_service(expected_dimension=0)


# -- provider result validation --------------------------------------------


def test_wrong_vector_count_is_rejected() -> None:
    inner = StubEmbeddings()
    inner.embed_documents = lambda texts: [[1.0, 2.0, 3.0, 4.0]]  # type: ignore[method-assign]
    service = make_service(inner)

    with pytest.raises(EmbeddingError, match="returned 1 vectors for 2 texts"):
        service.embed_documents(["one", "two"])


def test_wrong_dimension_is_rejected_with_model_guidance() -> None:
    inner = StubEmbeddings()
    inner.return_value = [0.1, 0.2, 0.3]
    service = make_service(inner, expected_dimension=4)

    with pytest.raises(EmbeddingDimensionError, match="expects 4"):
        service.embed_query("docker")


def test_non_numeric_and_non_finite_values_are_rejected() -> None:
    inner = StubEmbeddings()
    service = make_service(inner)
    inner.return_value = [0.1, "0.2", 0.3, 0.4]

    with pytest.raises(EmbeddingDimensionError, match="non-numeric"):
        service.embed_query("docker")

    inner.return_value = [0.1, float("nan"), 0.3, 0.4]
    with pytest.raises(EmbeddingDimensionError, match="non-finite"):
        service.embed_query("kubectl")


def test_empty_vector_is_rejected() -> None:
    inner = StubEmbeddings()
    inner.return_value = []
    service = make_service(inner)

    with pytest.raises(EmbeddingDimensionError, match="empty"):
        service.embed_query("docker")


def test_unexpected_provider_shape_is_rejected() -> None:
    inner = StubEmbeddings()
    inner.embed_documents = lambda texts: "not a list"  # type: ignore[method-assign]
    service = make_service(inner)

    with pytest.raises(EmbeddingError, match="unexpected result"):
        service.embed_documents(["one"])


# -- retries and safe errors ------------------------------------------------


def test_transient_error_is_retried_with_bounded_jittered_backoff() -> None:
    inner = StubEmbeddings(error=TimeoutError("read timed out"))
    inner.failures_left = 2
    sleep = SleepRecorder()
    service = make_service(
        inner,
        max_retries=4,
        base_delay=1.0,
        max_delay=2.0,
        jitter=0.25,
        rng=FixedRng(1.0),
        sleep=sleep,
    )

    vector = service.embed_query("docker")

    assert len(vector) == 4
    assert inner.query_calls == ["docker", "docker", "docker"]
    # 1.0 * 1.25 = 1.25, then 2.0 * 1.25 is capped at max_delay 2.0.
    assert sleep.waits == [1.25, 2.0]


def test_transient_error_stops_at_max_retries() -> None:
    inner = StubEmbeddings(error=ConnectionError("connection reset"))
    inner.failures_left = -1
    sleep = SleepRecorder()
    service = make_service(inner, max_retries=3, base_delay=0.5, max_delay=4.0, sleep=sleep)

    with pytest.raises(EmbeddingError, match="after 3 attempts"):
        service.embed_documents(["docker"])

    assert len(inner.document_calls) == 3
    assert len(sleep.waits) == 2
    assert all(0 <= wait <= 4.0 for wait in sleep.waits)


def test_non_transient_error_is_not_retried_and_hides_provider_text() -> None:
    secret = "AIzaSyVerySecretKey1234567890"
    inner = StubEmbeddings(error=PermissionError(f"bad key {secret}"))
    inner.failures_left = -1
    sleep = SleepRecorder()
    service = make_service(inner, sleep=sleep)

    with pytest.raises(EmbeddingError) as info:
        service.embed_query("docker")

    assert info.value.__cause__ is inner.error
    assert secret not in str(info.value)
    assert "Check the Gemini API key" in str(info.value)
    assert len(inner.query_calls) == 1
    assert sleep.waits == []


def test_rate_limit_quota_and_missing_key_are_not_retried() -> None:
    for error in (
        RateLimitError("rate limited"),
        QuotaExhaustedError("quota used up"),
        MissingAPIKeyError("no key"),
    ):
        inner = StubEmbeddings(error=error)
        inner.failures_left = -1
        service = make_service(inner)

        with pytest.raises(type(error)):
            service.embed_query("docker")

        assert len(inner.query_calls) == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError("timeout"), True),
        (ConnectionError("reset"), True),
        (RuntimeError("503 Service Unavailable"), True),
        (RuntimeError("deadline exceeded"), True),
        (ValueError("bad input"), False),
        (PermissionError("denied"), False),
        (RuntimeError("unknown model"), False),
        (RateLimitError("429"), False),
    ],
)
def test_transient_error_detection(error: Exception, expected: bool) -> None:
    assert is_transient_error(error) is expected
