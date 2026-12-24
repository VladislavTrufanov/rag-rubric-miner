"""Offline fixtures: scripted GenAI transport, fake clock, temp SQLite cache.

Nothing here touches the network: the SDK transport is replaced by
``FakeTransport`` and socket connections are blocked for every test.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel
from tenacity import wait_fixed

from rag_rubric_miner.cache import SqliteCache
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.schemas import CriterionJudgement, CriterionName, JudgeResponsePayload

FAITHFULNESS_REASONING = "Every claim in the answer is supported by the retrieved chunks."
COMPLETENESS_REASONING = "The answer addresses both parts of the user question directly."
ABSTENTION_REASONING = "The answer abstains because the context does not contain the fact."


@dataclass(frozen=True, slots=True)
class TransportCall:
    """One recorded call into the (fake) GenAI transport."""

    kind: Literal["judge", "embed"]
    model: str
    temperature: float | None
    payload: str
    response_schema: type[BaseModel] | None


class FakeTransport:
    """Scripted ``GenAITransport`` that replays queued outputs and records calls."""

    def __init__(
        self,
        judge_outputs: Sequence[str | Exception] = (),
        embed_outputs: Sequence[list[float] | Exception] = (),
        events: list[str] | None = None,
    ) -> None:
        self.judge_outputs: list[str | Exception] = list(judge_outputs)
        self.embed_outputs: list[list[float] | Exception] = list(embed_outputs)
        self.calls: list[TransportCall] = []
        self.events: list[str] = [] if events is None else events

    def generate_content_text(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        response_schema: type[BaseModel],
    ) -> str:
        self.events.append("transport")
        self.calls.append(TransportCall("judge", model, temperature, prompt, response_schema))
        if not self.judge_outputs:
            raise AssertionError("FakeTransport has no scripted judge output left.")
        outcome = self.judge_outputs.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def embed_text(self, *, model: str, text: str) -> list[float]:
        self.events.append("transport")
        self.calls.append(TransportCall("embed", model, None, text, None))
        if not self.embed_outputs:
            raise AssertionError("FakeTransport has no scripted embedding output left.")
        outcome = self.embed_outputs.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class RecordingLimiter:
    """Rate limiter stub that only counts acquisitions."""

    def __init__(self, events: list[str] | None = None) -> None:
        self.calls = 0
        self.events: list[str] = [] if events is None else events

    def acquire(self) -> None:
        self.calls += 1
        self.events.append("limiter")


class FakeClock:
    """Deterministic clock; ``sleep`` advances time instead of blocking."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def _blocked(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access is forbidden in offline unit tests.")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield


@pytest.fixture
def cache_db_path(tmp_path: Path) -> Path:
    return tmp_path / "cache" / "llm_cache.sqlite3"


@pytest.fixture
def cache(cache_db_path: Path) -> Iterator[SqliteCache]:
    sqlite_cache = SqliteCache(cache_db_path)
    try:
        yield sqlite_cache
    finally:
        sqlite_cache.close()


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def judge_limiter() -> RecordingLimiter:
    return RecordingLimiter()


@pytest.fixture
def embedding_limiter() -> RecordingLimiter:
    return RecordingLimiter()


@pytest.fixture
def fake_transport() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def sample_judge_payload() -> JudgeResponsePayload:
    return JudgeResponsePayload(
        judgements=[
            CriterionJudgement(
                criterion=CriterionName.FAITHFULNESS,
                reasoning=FAITHFULNESS_REASONING,
                score=3,
            ),
            CriterionJudgement(
                criterion=CriterionName.COMPLETENESS,
                reasoning=COMPLETENESS_REASONING,
                score=2,
            ),
            CriterionJudgement(
                criterion=CriterionName.ABSTENTION,
                reasoning=ABSTENTION_REASONING,
                score=1,
            ),
        ]
    )


@pytest.fixture
def sample_judge_json(sample_judge_payload: JudgeResponsePayload) -> str:
    return sample_judge_payload.model_dump_json()


@pytest.fixture
def sample_embedding() -> list[float]:
    return [0.125, -0.5, 0.75, 1.0]


@pytest.fixture
def llm_client(
    fake_transport: FakeTransport,
    cache: SqliteCache,
    judge_limiter: RecordingLimiter,
    embedding_limiter: RecordingLimiter,
    fake_clock: FakeClock,
) -> LlmClient:
    return LlmClient(
        transport=fake_transport,
        cache=cache,
        judge_rate_limiter=judge_limiter,
        embedding_rate_limiter=embedding_limiter,
        clock=fake_clock.clock,
        sleeper=fake_clock.sleep,
        retry_wait=wait_fixed(0.0),
    )
