"""Offline tests for ``pipeline.py``: batch wiring, client memoisation, guard rails."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from conftest import FakeTransport
from rag_rubric_miner.judge import load_rubric
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.pipeline import PipelineInputError, run_pipeline
from rag_rubric_miner.schemas import (
    ContextChunk,
    CriterionJudgement,
    CriterionName,
    JudgeResponsePayload,
    RagTrace,
    ScoreValue,
)

RUBRIC_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "configs" / "rubrics" / "rag_qa_v1.yaml"
)
REASONING: Final[str] = "Evidence is quoted from doc_a and supports the claim."
GOOD_ANSWER: Final[str] = "Refunds are accepted within 30 days [doc_a]."


def _trace(trace_id: str) -> RagTrace:
    return RagTrace(
        trace_id=trace_id,
        question=f"What is the refund window ({trace_id})?",
        retrieved_contexts=[ContextChunk(doc_id="doc_a", text="Refunds accepted in 30 days.")],
        model_answer=GOOD_ANSWER,
    )


def _passing_judge_json() -> str:
    scores: tuple[ScoreValue, ScoreValue, ScoreValue] = (3, 3, 3)
    return JudgeResponsePayload(
        judgements=[
            CriterionJudgement(criterion=name, reasoning=REASONING, score=score)
            for name, score in zip(CriterionName, scores, strict=True)
        ]
    ).model_dump_json()


def test_run_pipeline_accepts_injected_client(
    fake_transport: FakeTransport, llm_client: LlmClient
) -> None:
    rubric = load_rubric(RUBRIC_PATH)
    fake_transport.judge_outputs.append(_passing_judge_json())

    report = run_pipeline(
        [_trace("t1")], rubric=rubric, client=llm_client, fail_under_threshold=0.5
    )

    assert (report.total_traces, report.pass_count, report.gate_passed) == (1, 1, True)
    assert report.clusters == []


def test_run_pipeline_memoizes_client_factory(
    fake_transport: FakeTransport, llm_client: LlmClient
) -> None:
    rubric = load_rubric(RUBRIC_PATH)
    built: list[str] = []

    def _factory() -> LlmClient:
        built.append("built")
        return llm_client

    fake_transport.judge_outputs.extend([_passing_judge_json(), _passing_judge_json()])

    report = run_pipeline([_trace("t2"), _trace("t3")], rubric=rubric, client_factory=_factory)

    assert built == ["built"]
    assert (report.total_traces, report.pass_count) == (2, 2)


def test_run_pipeline_rejects_bad_wiring(llm_client: LlmClient) -> None:
    rubric = load_rubric(RUBRIC_PATH)
    traces = [_trace("t1")]

    with pytest.raises(PipelineInputError):
        run_pipeline(traces, rubric=rubric)
    with pytest.raises(PipelineInputError):
        run_pipeline(traces, rubric=rubric, client=llm_client, client_factory=lambda: llm_client)
    with pytest.raises(PipelineInputError):
        run_pipeline([*traces, *traces], rubric=rubric, client=llm_client)
    with pytest.raises(PipelineInputError):
        run_pipeline(traces, rubric=rubric, client=llm_client, distance_threshold=0.0)


def test_run_pipeline_empty_batch_skips_client_factory() -> None:
    rubric = load_rubric(RUBRIC_PATH)
    built: list[str] = []

    def _factory() -> LlmClient:
        built.append("built")
        raise AssertionError("empty batch must not build a GenAI client")

    report = run_pipeline([], rubric=rubric, client_factory=_factory)

    assert built == []
    assert (report.total_traces, report.pass_rate, report.gate_passed) == (0, 0.0, False)
    assert report.clusters == []
