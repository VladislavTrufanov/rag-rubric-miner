"""Offline tests for the ``google-genai`` transport adapter (``transport.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google import genai
from google.genai import errors, types

from rag_rubric_miner.llm_client import (
    LlmPermanentError,
    LlmResponseValidationError,
    LlmTransientError,
)
from rag_rubric_miner.schemas import JudgeResponsePayload
from rag_rubric_miner.transport import GoogleGenAITransport

JUDGE_MODEL = "gemma-4-31b-it"
EMBED_MODEL = "embedding-2"


class _FakeModels:
    """Records SDK kwargs and replays a scripted response or error."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def embed_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class _FakeClientFactory:
    """Stands in for ``genai.Client`` so no HTTP session is ever created."""

    def __init__(self, models: _FakeModels) -> None:
        self._models = models

    def __call__(self, *, api_key: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(models=self._models)


def _offline_transport(
    monkeypatch: pytest.MonkeyPatch, outcome: object
) -> tuple[GoogleGenAITransport, _FakeModels]:
    models = _FakeModels(outcome)
    monkeypatch.setattr(genai, "Client", _FakeClientFactory(models))
    return GoogleGenAITransport(api_key="offline-test-key"), models


def test_generate_content_text_requests_a_zero_temperature_json_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(text='{"judgements": []}')
    transport, models = _offline_transport(monkeypatch, response)

    text = transport.generate_content_text(
        model=JUDGE_MODEL,
        prompt="judge this trace",
        temperature=0.0,
        response_schema=JudgeResponsePayload,
    )

    assert text == '{"judgements": []}'
    call = models.calls[0]
    config = call["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert call["model"] == JUDGE_MODEL
    assert call["contents"] == "judge this trace"
    assert config.temperature == 0.0
    assert config.response_mime_type == "application/json"
    assert config.response_schema is JudgeResponsePayload


def test_embed_text_returns_the_first_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    response = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.25, -1.5])])
    transport, models = _offline_transport(monkeypatch, response)

    vector = transport.embed_text(model=EMBED_MODEL, text="missing citation")

    assert vector == [0.25, -1.5]
    assert models.calls == [{"model": EMBED_MODEL, "contents": "missing citation"}]


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(429, LlmTransientError), (503, LlmTransientError), (400, LlmPermanentError)],
    ids=["quota", "unavailable", "bad-request"],
)
def test_sdk_errors_become_retryable_or_permanent_client_errors(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: type[Exception]
) -> None:
    error = errors.APIError(status_code, {"error": {"message": "gateway said no"}}, None)
    transport, _ = _offline_transport(monkeypatch, error)

    with pytest.raises(expected, match=str(status_code)):
        transport.generate_content_text(
            model=JUDGE_MODEL,
            prompt="judge this trace",
            temperature=0.0,
            response_schema=JudgeResponsePayload,
        )
    with pytest.raises(expected, match=str(status_code)):
        transport.embed_text(model=EMBED_MODEL, text="missing citation")


def test_missing_sdk_payloads_raise_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    text_less, _ = _offline_transport(monkeypatch, SimpleNamespace(text=None))
    no_embeddings, _ = _offline_transport(monkeypatch, SimpleNamespace(embeddings=None))
    no_values, _ = _offline_transport(
        monkeypatch, SimpleNamespace(embeddings=[SimpleNamespace(values=None)])
    )

    with pytest.raises(LlmResponseValidationError):
        text_less.generate_content_text(
            model=JUDGE_MODEL,
            prompt="judge this trace",
            temperature=0.0,
            response_schema=JudgeResponsePayload,
        )
    with pytest.raises(LlmResponseValidationError):
        no_embeddings.embed_text(model=EMBED_MODEL, text="missing citation")
    with pytest.raises(LlmResponseValidationError):
        no_values.embed_text(model=EMBED_MODEL, text="missing citation")
