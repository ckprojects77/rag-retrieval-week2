"""Stage 2 embedding service: validation, caching and safe errors.

The Week 1 module :mod:`src.config` already creates paced Gemini embeddings
(:func:`src.config.create_gemini_embeddings`) with batch control, quota
detection and rate-limit retries. This module adds the pieces that retrieval
and generation need:

* one shared object for document and query embeddings;
* a bounded LRU cache so repeated questions and chunks are not embedded
  again;
* retry with bounded exponential backoff and jitter for temporary network
  errors only;
* strict vector validation (count, dimension, numeric and finite values);
* safe error messages that never echo a provider message that may hold a key.

The default model is ``models/gemini-embedding-001`` with 3072 dimensions.
The dimension check is enabled by default for real Gemini embeddings and can
be set explicitly for a custom embeddings object in tests.

Typical use::

    from src.embeddings import create_embeddings

    embeddings = create_embeddings()
    vector = embeddings.embed_query("What is a Kubernetes pod?")
"""

from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Mapping, Sequence

from src.common import (
    MissingAPIKeyError,
    PipelineError,
    QuotaExhaustedError,
    RateLimitError,
)
from src.config import DEFAULT_EMBEDDING_MODEL, create_gemini_embeddings
from src.logging_utils import redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIMENSION = 3072
"""Vector size for ``models/gemini-embedding-001``."""

DEFAULT_CACHE_SIZE = 512
"""Maximum cached texts (documents and queries together)."""

DEFAULT_MAX_RETRIES = 3
"""Attempts for one embedding call on a temporary network error."""

DEFAULT_BASE_DELAY = 0.5
"""First backoff wait in seconds for a temporary network error."""

DEFAULT_MAX_DELAY = 8.0
"""Upper bound for one backoff wait, in seconds."""

DEFAULT_JITTER = 0.25
"""Extra random fraction added to one wait, between 0 and this value."""

MAX_EMBED_TEXT_LENGTH = 32_000
"""Longest text accepted by the embedding service, in characters."""

_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "deadline exceeded",
    "temporarily unavailable",
    "service unavailable",
    "connection reset",
    "connection aborted",
    "connection refused",
    "broken pipe",
    "503",
    "502",
    "504",
)


class EmbeddingError(PipelineError):
    """Raised when the embedding provider fails in a way the user must see."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when a vector has an unexpected size or invalid values."""


def resolve_embedding_model(model: str | None = None) -> str:
    """Return the embedding model name from the argument, environment or default."""
    value = model or os.getenv("GEMINI_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    resolved = str(value).strip()
    if not resolved:
        raise ValueError("The embedding model name must not be empty.")
    return resolved


def is_transient_error(exc: BaseException) -> bool:
    """Return ``True`` for a temporary network or service error.

    Rate-limit and quota errors are handled by the Gemini wrapper and are
    never treated as generic transient errors here. Bad input, bad keys and
    invalid results are not retried.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _TRANSIENT_MARKERS)


def _validate_text(text: str, *, position: int | None = None) -> str:
    where = f" at position {position}" if position is not None else ""
    if not isinstance(text, str):
        raise ValueError(f"Embedding input{where} must be text, got {type(text).__name__}.")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Embedding input{where} is empty.")
    if len(text) > MAX_EMBED_TEXT_LENGTH:
        raise ValueError(
            f"Embedding input{where} is too long ({len(text)} characters). "
            f"Keep it under {MAX_EMBED_TEXT_LENGTH} characters."
        )
    return text


class EmbeddingService:
    """Validate, cache and safely call an embeddings object.

    Args:
        inner: LangChain-style embeddings object with ``embed_documents`` and
            ``embed_query``.
        model: Model name recorded for diagnostics. Defaults to the
            environment or ``models/gemini-embedding-001``.
        expected_dimension: Required vector length. ``None`` disables the
            dimension check. Real Gemini embeddings use 3072.
        cache_size: Maximum cached texts. ``0`` disables the cache.
        max_retries: Attempts for one call on a temporary network error.
        base_delay: First backoff wait in seconds.
        max_delay: Upper bound for one backoff wait in seconds.
        jitter: Extra random fraction added to a wait, between 0 and 1.
        sleep: Sleep function. Tests inject a recorder.
        rng: Random generator with ``uniform``. Tests inject a fixed one.
    """

    def __init__(
        self,
        inner,
        *,
        model: str | None = None,
        expected_dimension: int | None = None,
        cache_size: int = DEFAULT_CACHE_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY,
        max_delay: float = DEFAULT_MAX_DELAY,
        jitter: float = DEFAULT_JITTER,
        sleep: Callable[[float], None] = time.sleep,
        rng: Any | None = None,
    ) -> None:
        if inner is None or not callable(getattr(inner, "embed_documents", None)) or not callable(
            getattr(inner, "embed_query", None)
        ):
            raise TypeError("inner must provide embed_documents and embed_query.")
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 0:
            raise ValueError("cache_size must be a whole number of 0 or greater.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
            raise ValueError("max_retries must be a whole number of 1 or greater.")
        if base_delay < 0 or max_delay < 0:
            raise ValueError("base_delay and max_delay must be 0 or greater.")
        if not 0.0 <= jitter <= 1.0:
            raise ValueError("jitter must be between 0.0 and 1.0.")
        if expected_dimension is not None:
            if (
                isinstance(expected_dimension, bool)
                or not isinstance(expected_dimension, int)
                or expected_dimension < 1
            ):
                raise ValueError("expected_dimension must be a positive whole number.")

        self.inner = inner
        self.model = resolve_embedding_model(model)
        self.expected_dimension = expected_dimension
        self.cache_size = cache_size
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.RLock()
        self.request_count = 0
        self.cache_hits = 0

    # -- public API --------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a list of texts, reusing cached vectors.

        Raises:
            ValueError: If ``texts`` is not a sequence of non-empty text.
            EmbeddingError: If the provider fails.
            EmbeddingDimensionError: If a vector is invalid.
        """
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise ValueError("embed_documents expects a list of texts, not one text.")
        cleaned: list[str] = []
        for position, text in enumerate(texts):
            cleaned.append(_validate_text(text, position=position))
        if not cleaned:
            return []

        pending_positions: list[int] = []
        pending_texts: list[str] = []
        with self._lock:
            for position, text in enumerate(cleaned):
                if text in self._cache:
                    self._cache.move_to_end(text)
                    self.cache_hits += 1
                else:
                    # The same new text may appear twice in one call.
                    if text not in pending_texts:
                        pending_positions.append(position)
                        pending_texts.append(text)

            if pending_texts:
                raw_vectors = self._call("embed_documents", pending_texts)
                vectors = self._validate_vectors(raw_vectors, len(pending_texts))
                for text, vector in zip(pending_texts, vectors):
                    self._remember(text, vector)

            return [list(self._cache[text]) for text in cleaned]

    def embed_query(self, text: str) -> list[float]:
        """Embed one query, using the cache when possible."""
        cleaned = _validate_text(text)
        with self._lock:
            if cleaned in self._cache:
                self._cache.move_to_end(cleaned)
                self.cache_hits += 1
                return list(self._cache[cleaned])

            raw_vector = self._call("embed_query", cleaned)
            vectors = self._validate_vectors([raw_vector], 1)
            self._remember(cleaned, vectors[0])
            return list(vectors[0])

    def clear_cache(self) -> None:
        """Remove every cached vector."""
        with self._lock:
            self._cache.clear()

    @property
    def cache_entries(self) -> int:
        """Number of texts currently in the cache."""
        with self._lock:
            return len(self._cache)

    # -- internals ---------------------------------------------------------

    def _remember(self, text: str, vector: list[float]) -> None:
        if self.cache_size == 0:
            return
        self._cache[text] = list(vector)
        self._cache.move_to_end(text)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _call(self, method_name: str, payload: Any) -> Any:
        method = getattr(self.inner, method_name)
        for attempt in range(1, self.max_retries + 1):
            self.request_count += 1
            try:
                return method(payload)
            except (QuotaExhaustedError, RateLimitError, MissingAPIKeyError):
                raise
            except Exception as exc:
                if not is_transient_error(exc):
                    logger.warning(
                        "Embedding request failed (method=%s, error=%s): %s",
                        method_name,
                        type(exc).__name__,
                        redact_secrets(str(exc))[:300],
                    )
                    raise EmbeddingError(
                        "The embedding provider rejected the request. Check the "
                        "Gemini API key, the embedding model name and the account "
                        "quota, then try again."
                    ) from exc
                if attempt == self.max_retries:
                    logger.warning(
                        "Embedding request failed after %d attempts (method=%s).",
                        self.max_retries,
                        method_name,
                    )
                    raise EmbeddingError(
                        f"The embedding provider did not answer after "
                        f"{self.max_retries} attempts (temporary network error). "
                        "Try again in a moment."
                    ) from exc

                wait = self._backoff_delay(attempt)
                logger.warning(
                    "Temporary embedding error (attempt %d/%d, method=%s). "
                    "Waiting %.2fs.",
                    attempt,
                    self.max_retries,
                    method_name,
                    wait,
                )
                self._sleep(wait)

        raise EmbeddingError("The embedding request failed.")  # pragma: no cover

    def _backoff_delay(self, attempt: int) -> float:
        """Bounded exponential backoff with jitter, in seconds."""
        base = self.base_delay * (2 ** (attempt - 1))
        jittered = base + self._rng.uniform(0.0, self.jitter * base)
        return max(0.0, min(jittered, self.max_delay))

    def _validate_vectors(
        self,
        raw_vectors: Any,
        expected_count: int,
    ) -> list[list[float]]:
        if isinstance(raw_vectors, (str, bytes)) or not isinstance(raw_vectors, Sequence):
            raise EmbeddingError(
                "The embedding provider returned an unexpected result. "
                "Nothing was used."
            )
        if len(raw_vectors) != expected_count:
            raise EmbeddingError(
                f"The embedding provider returned {len(raw_vectors)} vectors for "
                f"{expected_count} texts. Nothing was used. Check the embedding "
                "model and the API key."
            )
        return [
            self._validate_vector(vector, position)
            for position, vector in enumerate(raw_vectors)
        ]

    def _validate_vector(self, vector: Any, position: int) -> list[float]:
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise EmbeddingDimensionError(
                f"Vector {position} is not a list of numbers. Nothing was used."
            )
        dimension = len(vector)
        if dimension == 0:
            raise EmbeddingDimensionError(
                f"Vector {position} is empty. Nothing was used."
            )
        if self.expected_dimension is not None and dimension != self.expected_dimension:
            raise EmbeddingDimensionError(
                f"Vector {position} has {dimension} values, but the configured "
                f"model expects {self.expected_dimension}. Use the same embedding "
                "model that built the index."
            )
        result: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingDimensionError(
                    f"Vector {position} holds a non-numeric value. Nothing was used."
                )
            number = float(value)
            if not math.isfinite(number):
                raise EmbeddingDimensionError(
                    f"Vector {position} holds a non-finite value. Nothing was used."
                )
            result.append(number)
        return result


def create_embeddings(
    *,
    model: str | None = None,
    api_key: str | None = None,
    inner=None,
    expected_dimension: int | None = None,
    cache_size: int = DEFAULT_CACHE_SIZE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    jitter: float = DEFAULT_JITTER,
    sleep: Callable[[float], None] | None = None,
    rng: Any | None = None,
) -> EmbeddingService:
    """Create the Stage 2 embedding service.

    Args:
        model: Gemini embedding model. Defaults to ``GEMINI_EMBEDDING_MODEL``
            in ``.env``, then ``models/gemini-embedding-001``.
        api_key: Explicit API key. Defaults to the environment.
        inner: Custom embeddings object, used by tests. When given, the
            Gemini client is not created.
        expected_dimension: Required vector length. For real Gemini embeddings
            the default is 3072. For a custom ``inner`` the default is ``None``
            unless set here.
        cache_size, max_retries, base_delay, max_delay, jitter, sleep, rng:
            See :class:`EmbeddingService`.

    Raises:
        MissingAPIKeyError: If no API key is configured for real embeddings.
    """
    resolved_model = resolve_embedding_model(model)
    if inner is None:
        inner = create_gemini_embeddings(
            model=resolved_model,
            api_key=api_key,
            sleep=sleep,
        )
        if expected_dimension is None:
            expected_dimension = DEFAULT_EMBEDDING_DIMENSION

    return EmbeddingService(
        inner,
        model=resolved_model,
        expected_dimension=expected_dimension,
        cache_size=cache_size,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
        sleep=sleep or time.sleep,
        rng=rng,
    )


__all__ = [
    "DEFAULT_BASE_DELAY",
    "DEFAULT_CACHE_SIZE",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_JITTER",
    "DEFAULT_MAX_DELAY",
    "DEFAULT_MAX_RETRIES",
    "EmbeddingDimensionError",
    "EmbeddingError",
    "EmbeddingService",
    "MAX_EMBED_TEXT_LENGTH",
    "create_embeddings",
    "is_transient_error",
    "resolve_embedding_model",
]
