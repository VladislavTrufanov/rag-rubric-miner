"""Offline tests for the cached GenAI client (``llm_client.py``)."""

from __future__ import annotations

import pytest
from tenacity import wait_fixed

from conftest import FakeClock, FakeTransport, RecordingLimiter, TransportCall
from rag_rubric_miner.cache import SqliteCache
from rag_rubric_miner.llm_client import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_ATTEMPTS,
    JUDGE_TEMPERATURE,
    LlmClient,
    LlmError,
    LlmPermanentError,
    LlmResponseValidationError,
    LlmTransientError,
    TokenBucketRateLimiter,
    classify_status,
)
from rag_rubric_miner.schemas import JudgeResponsePayload

PROMPT = "Judge this trace.\nQuestion: What is the refund window?"
RUBRIC = "rag_qa_v1"


def _client(
    transport: FakeTransport,
    cache: SqliteCache,
    clock: FakeClock,
    judge_limiter: RecordingLimiter | None = None,
) -> LlmClient:
    return LlmClient(
        transport=transport,
        cache=cache,
        judge_rate_limiter=judge_limiter or RecordingLimiter(),
        embedding_rate_limiter=RecordingLimiter(),
        clock=clock.clock,
        sleeper=clock.sleep,
        retry_wait=wait_fixed(0.0),
    )


def test_judge_cache_reuse_normalisation_and_rubric_partition(
    llm_client: LlmClient,
    fake_transport: FakeTransport,
    judge_limiter: RecordingLimiter,
    sample_judge_json: str,
) -> None:
    fake_transport.judge_outputs.extend([sample_judge_json, sample_judge_json])

    first = llm_client.judge(prompt=PROMPT, rubric_version=RUBRIC)
    hit = llm_client.judge(prompt=f"  {PROMPT}  \r\n", rubric_version=RUBRIC)
    other_rubric = llm_client.judge(prompt=PROMPT, rubric_version="rag_qa_v2")

    assert (first.from_cache, hit.from_cache, other_rubric.from_cache) == (False, True, False)
    assert first.value == hit.value
    assert first.value == JudgeResponsePayload.model_validate_json(sample_judge_json)
    assert judge_limiter.calls == 2
    assert len(fake_transport.calls) == 2


def test_embed_miss_then_hit_uses_only_the_embedding_limiter(
    llm_client: LlmClient,
    fake_transport: FakeTransport,
    judge_limiter: RecordingLimiter,
    embedding_limiter: RecordingLimiter,
    sample_embedding: list[float],
) -> None:
    fake_transport.embed_outputs.append(sample_embedding)

    first = llm_client.embed(text=PROMPT, rubric_version=RUBRIC)
    second = llm_client.embed(text=PROMPT, rubric_version=RUBRIC)

    assert (first.from_cache, second.from_cache) == (False, True)
    assert first.value == second.value == sample_embedding
    assert (judge_limiter.calls, embedding_limiter.calls) == (0, 1)
    assert len(fake_transport.calls) == 1


def test_transport_receives_exact_request_parameters(
    llm_client: LlmClient,
    fake_transport: FakeTransport,
    sample_judge_json: str,
    sample_embedding: list[float],
) -> None:
    fake_transport.judge_outputs.append(sample_judge_json)
    fake_transport.embed_outputs.append(sample_embedding)

    llm_client.judge(prompt=PROMPT, rubric_version=RUBRIC)
    llm_client.embed(text="critique text", rubric_version=RUBRIC)
    judge_call, embed_call = fake_transport.calls

    assert judge_call == TransportCall(
        "judge", DEFAULT_JUDGE_MODEL, JUDGE_TEMPERATURE, PROMPT, JudgeResponsePayload
    )
    assert judge_call.temperature == 0.0
    assert embed_call.kind == "embed"
    assert embed_call.model == DEFAULT_EMBEDDING_MODEL
    assert embed_call.payload == "critique text"
    assert embed_call.temperature is None


def test_transient_error_is_retried_until_success(
    cache: SqliteCache, fake_clock: FakeClock, sample_judge_json: str
) -> None:
    transport = FakeTransport(
        judge_outputs=[LlmTransientError("429"), LlmTransientError("503"), sample_judge_json]
    )
    client = _client(transport, cache, fake_clock)

    result = client.judge(prompt=PROMPT, rubric_version=RUBRIC)

    assert result.from_cache is False
    assert len(transport.calls) == 3


def test_permanent_errors_are_not_retried_and_transient_ones_are_bounded(
    cache: SqliteCache,
    fake_clock: FakeClock,
    sample_judge_json: str,
    sample_embedding: list[float],
) -> None:
    permanent = FakeTransport(judge_outputs=[LlmPermanentError("400"), sample_judge_json])
    with pytest.raises(LlmPermanentError):
        _client(permanent, cache, fake_clock).judge(prompt=PROMPT, rubric_version=RUBRIC)
    assert len(permanent.calls) == 1

    transient = FakeTransport(
        judge_outputs=[LlmTransientError("503")] * DEFAULT_MAX_ATTEMPTS,
        embed_outputs=[LlmTransientError("429"), sample_embedding],
    )
    with pytest.raises(LlmTransientError):
        _client(transient, cache, fake_clock).judge(prompt=PROMPT, rubric_version=RUBRIC)
    embedded = _client(transient, cache, fake_clock).embed(text="critique", rubric_version=RUBRIC)

    assert len(transient.calls) == DEFAULT_MAX_ATTEMPTS + 2
    assert len(fake_clock.sleeps) == DEFAULT_MAX_ATTEMPTS - 1 + 1
    assert embedded.value == sample_embedding


def test_rate_limiter_runs_before_every_transport_attempt(
    cache: SqliteCache, fake_clock: FakeClock, sample_judge_json: str
) -> None:
    events: list[str] = []
    transport = FakeTransport(
        judge_outputs=[LlmTransientError("429"), sample_judge_json], events=events
    )
    client = _client(transport, cache, fake_clock, RecordingLimiter(events))

    client.judge(prompt=PROMPT, rubric_version=RUBRIC)

    assert events == ["limiter", "transport", "limiter", "transport"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-json",
        '{"judgements": []}',
        '{"judgements": [{"criterion": "faithfulness", "reasoning": "short", "score": 3}]}',
        '{"judgements": [{"criterion": "faithfulness", "reasoning": "long enough", "score": 4}]}',
        '{"judgements": [{"criterion": "unknown", "reasoning": "long enough", "score": 3}]}',
    ],
    ids=["not-json", "empty", "short-reasoning", "bad-score", "unknown-criterion"],
)
def test_invalid_judge_payloads_are_neither_retried_nor_cached(
    llm_client: LlmClient,
    fake_transport: FakeTransport,
    bad_payload: str,
    sample_judge_json: str,
) -> None:
    fake_transport.judge_outputs.extend([bad_payload, sample_judge_json])

    with pytest.raises(LlmResponseValidationError):
        llm_client.judge(prompt=PROMPT, rubric_version=RUBRIC)
    recovered = llm_client.judge(prompt=PROMPT, rubric_version=RUBRIC)

    assert recovered.from_cache is False
    assert len(fake_transport.calls) == 2


@pytest.mark.parametrize(
    "bad_vector", [[], [0.5, float("nan")], [float("inf")]], ids=["empty", "nan", "inf"]
)
def test_invalid_embedding_vectors_are_rejected(
    llm_client: LlmClient, fake_transport: FakeTransport, bad_vector: list[float]
) -> None:
    fake_transport.embed_outputs.append(bad_vector)

    with pytest.raises(LlmResponseValidationError):
        llm_client.embed(text="critique text", rubric_version=RUBRIC)


@pytest.mark.parametrize(
    ("prompt", "rubric"),
    [("", RUBRIC), ("   ", RUBRIC), (PROMPT, ""), (PROMPT, "  ")],
    ids=["empty-prompt", "blank-prompt", "empty-rubric", "blank-rubric"],
)
def test_empty_inputs_are_rejected(llm_client: LlmClient, prompt: str, rubric: str) -> None:
    with pytest.raises(ValueError):
        llm_client.judge(prompt=prompt, rubric_version=rubric)


def test_max_attempts_must_be_positive(fake_transport: FakeTransport, cache: SqliteCache) -> None:
    with pytest.raises(ValueError):
        LlmClient(transport=fake_transport, cache=cache, max_attempts=0)


def test_token_bucket_paces_after_burst_then_recovers(fake_clock: FakeClock) -> None:
    limiter = TokenBucketRateLimiter(rpm=60, clock=fake_clock.clock, sleeper=fake_clock.sleep)
    for _ in range(60):
        limiter.acquire()
    limiter.acquire()
    assert fake_clock.sleeps[0] == pytest.approx(1.0)

    fake_clock.now += 60.0
    for _ in range(60):
        limiter.acquire()

    assert len(fake_clock.sleeps) == 1


def test_token_bucket_with_rpm_one_paces_a_full_minute(fake_clock: FakeClock) -> None:
    limiter = TokenBucketRateLimiter(rpm=1, clock=fake_clock.clock, sleeper=fake_clock.sleep)
    limiter.acquire()
    limiter.acquire()

    assert len(fake_clock.sleeps) == 1
    assert fake_clock.sleeps[0] == pytest.approx(60.0)


def test_token_bucket_requires_a_positive_rpm() -> None:
    with pytest.raises(ValueError, match="rpm must be positive"):
        TokenBucketRateLimiter(rpm=0)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(429, LlmTransientError), (400, LlmPermanentError)],
    ids=["429", "400"],
)
def test_classify_status_maps_status_codes(status_code: int, expected: type[LlmError]) -> None:
    error = classify_status(status_code, "gateway said no")

    assert type(error) is expected
    assert str(status_code) in str(error)
