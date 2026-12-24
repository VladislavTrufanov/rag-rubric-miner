"""Cached, rate-limited GenAI client with schema-validated responses.

``LlmClient`` is the only door to the outside world. On every request it:
looks the normalised request up in the SQLite cache, and on a miss acquires a
rate-limiter token, calls a :class:`GenAITransport` with bounded retries on
transient failures, validates the response, and persists it. The SDK adapter
lives in :mod:`rag_rubric_miner.transport`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_base, wait_exponential_jitter

from rag_rubric_miner.cache import CacheKind, SqliteCache, make_cache_key
from rag_rubric_miner.schemas import JudgeResponsePayload

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL: Final[str] = "gemma-4-31b-it"
DEFAULT_EMBEDDING_MODEL: Final[str] = "embedding-2"
JUDGE_TEMPERATURE: Final[float] = 0.0
DEFAULT_MAX_ATTEMPTS: Final[int] = 3
DEFAULT_JUDGE_RPM: Final[int] = 30
DEFAULT_EMBEDDING_RPM: Final[int] = 60

_RETRY_JITTER_MAX_SECONDS: Final[float] = 8.0
_TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

T = TypeVar("T")


class LlmError(RuntimeError):
    """Base class for every failure raised by the client."""


class LlmTransientError(LlmError):
    """Retryable failure: quota exhaustion, timeouts, 5xx responses."""


class LlmPermanentError(LlmError):
    """Non-retryable failure: malformed request, auth, unknown model."""


class LlmResponseValidationError(LlmError):
    """The model returned output that violates the expected schema."""


class RateLimiter(Protocol):
    """Blocks until the next request may be issued."""

    def acquire(self) -> None: ...


class GenAITransport(Protocol):
    """Minimal synchronous SDK surface used by the pipeline."""

    def generate_content_text(
        self, *, model: str, prompt: str, temperature: float, response_schema: type[BaseModel]
    ) -> str: ...

    def embed_text(self, *, model: str, text: str) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class Cached(Generic[T]):
    """A response value plus whether it was served from the cache."""

    value: T
    from_cache: bool


def classify_status(status_code: int, message: str) -> LlmError:
    """Map an HTTP status code onto the matching client error."""
    detail = f"status={status_code}: {message}"
    if status_code in _TRANSIENT_STATUS_CODES:
        return LlmTransientError(f"Transient GenAI failure ({detail})")
    return LlmPermanentError(f"Permanent GenAI failure ({detail})")


def _require_text(value: str, name: str) -> str:
    """Return ``value`` without surrounding whitespace; blank input is a bug."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must not be blank.")
    return stripped


def _cache_key(kind: CacheKind, request: str, model: str, rubric_version: str) -> str:
    """Build a cache key from already-validated request parts."""
    return make_cache_key(kind=kind, request=request, model=model, rubric_version=rubric_version)


def _parse_judge_payload(raw: str) -> JudgeResponsePayload:
    """Validate raw judge output against :class:`JudgeResponsePayload`."""
    try:
        return JudgeResponsePayload.model_validate_json(raw)
    except ValidationError as exc:
        raise LlmResponseValidationError(f"Judge output failed validation: {exc}") from exc


def _validated_vector(vector: Sequence[float]) -> list[float]:
    """Return ``vector`` as floats, rejecting empty or non-finite embeddings."""
    values = [float(value) for value in vector]
    if not values or not all(math.isfinite(value) for value in values):
        raise LlmResponseValidationError("Embedding output must be non-empty finite floats.")
    return values


class LlmClient:
    """Cache-first facade over a :class:`GenAITransport` with retries and pacing."""

    def __init__(
        self,
        *,
        transport: GenAITransport,
        cache: SqliteCache,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        judge_rate_limiter: RateLimiter | None = None,
        embedding_rate_limiter: RateLimiter | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        retry_wait: wait_base | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")
        self._transport = transport
        self._cache = cache
        self._judge_model = judge_model
        self._embedding_model = embedding_model
        self._sleeper = sleeper
        self._max_attempts = max_attempts
        default_wait = wait_exponential_jitter(max=_RETRY_JITTER_MAX_SECONDS)
        self._retry_wait: wait_base = default_wait if retry_wait is None else retry_wait
        self._judge_limiter: RateLimiter = (
            TokenBucketRateLimiter(DEFAULT_JUDGE_RPM, clock=clock, sleeper=sleeper)
            if judge_rate_limiter is None
            else judge_rate_limiter
        )
        self._embedding_limiter: RateLimiter = (
            TokenBucketRateLimiter(DEFAULT_EMBEDDING_RPM, clock=clock, sleeper=sleeper)
            if embedding_rate_limiter is None
            else embedding_rate_limiter
        )

    def judge(self, *, prompt: str, rubric_version: str) -> Cached[JudgeResponsePayload]:
        """Return the rubric judgement for ``prompt``, served from cache when possible."""
        request = _require_text(prompt, "prompt")
        version = _require_text(rubric_version, "rubric_version")
        key = _cache_key(CacheKind.JUDGE, request, self._judge_model, version)
        cached = self._cache.get_judge_response(key)
        if cached is not None:
            logger.debug("Judge cache hit for rubric %s: %s", version, key)
            return Cached(value=cached, from_cache=True)
        raw = self._call_with_retries(
            limiter=self._judge_limiter,
            request=lambda: self._transport.generate_content_text(
                model=self._judge_model,
                prompt=request,
                temperature=JUDGE_TEMPERATURE,
                response_schema=JudgeResponsePayload,
            ),
        )
        payload = _parse_judge_payload(raw)
        self._cache.put_judge_response(
            key, payload, model=self._judge_model, rubric_version=version
        )
        return Cached(value=payload, from_cache=False)

    def embed(self, *, text: str, rubric_version: str) -> Cached[list[float]]:
        """Return the embedding for ``text``, served from cache when possible."""
        request = _require_text(text, "text")
        version = _require_text(rubric_version, "rubric_version")
        key = _cache_key(CacheKind.EMBEDDING, request, self._embedding_model, version)
        cached = self._cache.get_embedding(key)
        if cached is not None:
            logger.debug("Embedding cache hit for rubric %s: %s", version, key)
            return Cached(value=cached, from_cache=True)
        raw = self._call_with_retries(
            limiter=self._embedding_limiter,
            request=lambda: self._transport.embed_text(model=self._embedding_model, text=request),
        )
        vector = _validated_vector(raw)
        self._cache.put_embedding(key, vector, model=self._embedding_model, rubric_version=version)
        return Cached(value=vector, from_cache=False)

    def _call_with_retries(self, *, limiter: RateLimiter, request: Callable[[], T]) -> T:
        """Throttle, then call ``request`` with bounded retries on transient errors."""

        def throttled() -> T:
            limiter.acquire()
            return request()

        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._retry_wait,
            retry=retry_if_exception_type(LlmTransientError),
            sleep=self._sleeper,
            reraise=True,
        )
        return retrying(throttled)


class TokenBucketRateLimiter:
    """Paces requests to a requests-per-minute budget."""

    def __init__(
        self,
        rpm: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}.")
        self._capacity = float(rpm)
        self._refill_per_second = float(rpm) / 60.0
        self._clock = clock
        self._sleeper = sleeper
        self._tokens = self._capacity
        self._updated_at = clock()

    def acquire(self) -> None:
        """Consume one token, sleeping for the deficit when the bucket is empty."""
        now = self._clock()
        elapsed = max(now - self._updated_at, 0.0)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_per_second)
        self._updated_at = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return
        delay = (1.0 - self._tokens) / self._refill_per_second
        logger.debug("Rate limiter sleeping %.3fs before the next request", delay)
        self._sleeper(delay)
        self._tokens = 0.0
        self._updated_at = self._clock()
