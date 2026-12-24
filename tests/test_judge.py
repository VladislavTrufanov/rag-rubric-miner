"""Offline tests for Stage 2 (``judge.py``): rubric loading, prompt, verdicts."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from conftest import FakeTransport, RecordingLimiter
from rag_rubric_miner.judge import (
    CRITERION_ORDER,
    EMPTY_CONTEXT_PLACEHOLDER,
    IncompleteJudgeResponseError,
    JudgeError,
    RubricLoadError,
    TraceAlignmentError,
    audit_trace,
    judge_trace,
    load_rubric,
    render_contexts,
    render_prompt,
)
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.schemas import (
    ContextChunk,
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    DetErrorCode,
    JudgeResponsePayload,
    RagTrace,
    ScoreValue,
)

RUBRIC_PATH = Path(__file__).resolve().parents[1] / "configs" / "rubrics" / "rag_qa_v1.yaml"
RAW_RUBRIC = RUBRIC_PATH.read_text(encoding="utf-8")
RUBRIC = load_rubric(RUBRIC_PATH)
TRACE = RagTrace(
    trace_id="trace-001",
    question="What is the refund window?",
    retrieved_contexts=[
        ContextChunk(doc_id="doc_a", text="  Refunds are accepted within 30 days.  "),
        ContextChunk(doc_id="doc_b", text="Store credit lasts 90 days."),
    ],
    model_answer="Refunds are accepted within 30 days [doc_a].",
    expected_answerable=True,
)
Criteria = tuple[CriterionName, ...]
ScoreMap = dict[CriterionName, ScoreValue]
Scores3 = tuple[ScoreValue, ScoreValue, ScoreValue]
REASONING = "Every claim is supported by the retrieved doc_a chunk."


class Env(NamedTuple):
    """Judge wiring assembled from the shared ``conftest.py`` fixtures."""

    client: LlmClient
    transport: FakeTransport
    limiter: RecordingLimiter


@pytest.fixture
def env(
    llm_client: LlmClient, fake_transport: FakeTransport, judge_limiter: RecordingLimiter
) -> Env:
    return Env(llm_client, fake_transport, judge_limiter)


def _scores(faithful: ScoreValue, complete: ScoreValue, abstain: ScoreValue) -> ScoreMap:
    return dict(zip(CRITERION_ORDER, (faithful, complete, abstain), strict=True))


def _script(transport: FakeTransport, criteria: Criteria, scores: ScoreMap) -> None:
    payload = JudgeResponsePayload(
        judgements=[
            CriterionJudgement(criterion=name, reasoning=REASONING, score=scores[name])
            for name in criteria
        ]
    )
    transport.judge_outputs.append(payload.model_dump_json())


def _det(*, passed: bool) -> DeterministicCheckResult:
    codes = [] if passed else [DetErrorCode.EMPTY_OR_SHORT]
    return DeterministicCheckResult(trace_id=TRACE.trace_id, passed=passed, error_codes=codes)


def test_real_rubric_matches_contract() -> None:
    assert tuple(spec.name for spec in RUBRIC.criteria) == CRITERION_ORDER
    assert (RUBRIC.rubric_version, RUBRIC.rubric_language) == ("rag_qa_v1", "en")
    assert RUBRIC.pass_criteria.per_criterion_min == _scores(3, 2, 2)
    assert (RUBRIC.judge.model, RUBRIC.judge.temperature) == ("gemma-4-31b-it", 0.0)
    assert all(sorted(spec.anchors) == [1, 2, 3] for spec in RUBRIC.criteria)
    assert RUBRIC.prompt_variables == ["question", "retrieved_contexts", "model_answer"]
    assert "expected_answerable" in RUBRIC.forbidden_prompt_fields
    assert issubclass(RubricLoadError, JudgeError)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('name: "abstention"', 'name: "grounding"'),
        ('name: "completeness"', 'name: "faithfulness"'),
        ("{model_answer}", "{model_answer}{gold_answer}"),
        ("{question}", "{question} {unexpected}"),
        ("temperature: 0.0", "temperature: 0.7"),
        ('rubric_version: "rag_qa_v1"', 'rubric_version: ""'),
        ("abstention: 2}", "abstention: 4}"),
        (", abstention: 2}", "}"),
        ("      2: >", "      4: >"),
        ("gold answer", "gold_answer"),
        (RAW_RUBRIC, "- not a rubric\n"),
    ],
)
def test_load_rubric_rejects_broken_rubric(tmp_path: Path, old: str, new: str) -> None:
    mutated = RAW_RUBRIC.replace(old, new)
    assert mutated != RAW_RUBRIC
    broken = tmp_path / "broken.yaml"
    broken.write_text(mutated, encoding="utf-8")

    with pytest.raises(RubricLoadError):
        load_rubric(broken)
    with pytest.raises(RubricLoadError):
        load_rubric(tmp_path / "missing.yaml")


def test_rubric_language_is_optional_and_defaults_to_english(tmp_path: Path) -> None:
    stripped = RAW_RUBRIC.replace('rubric_language: "en"\n', "", 1)
    path = tmp_path / "no_language.yaml"
    path.write_text(stripped, encoding="utf-8")
    assert stripped != RAW_RUBRIC
    assert load_rubric(path).rubric_language == "en"


def test_render_contexts_and_prompt() -> None:
    assert render_contexts(TRACE.retrieved_contexts) == (
        "[doc_a] Refunds are accepted within 30 days.\n\n[doc_b] Store credit lasts 90 days."
    )
    assert render_contexts([]) == EMPTY_CONTEXT_PLACEHOLDER
    assert EMPTY_CONTEXT_PLACEHOLDER.strip() and "None" not in EMPTY_CONTEXT_PLACEHOLDER

    prompt = render_prompt(rubric=RUBRIC, trace=TRACE)

    assert prompt.startswith(RUBRIC.system_instruction.strip())
    assert TRACE.question in prompt and TRACE.model_answer in prompt
    assert "[doc_a] Refunds are accepted within 30 days." in prompt
    assert '{"judgements"' in prompt
    assert "{question}" not in prompt and "{retrieved_contexts}" not in prompt


@pytest.mark.parametrize("answerable", [True, False, None])
def test_prompt_never_renders_calibration_fields(answerable: bool | None) -> None:
    baseline = render_prompt(rubric=RUBRIC, trace=TRACE)
    variant = TRACE.model_copy(update={"expected_answerable": answerable})

    assert render_prompt(rubric=RUBRIC, trace=variant) == baseline
    assert all(field not in baseline for field in RUBRIC.forbidden_prompt_fields)


def test_judge_trace_verdict_cache_and_canonical_order(env: Env) -> None:
    _script(env.transport, tuple(reversed(CRITERION_ORDER)), _scores(3, 2, 2))
    verdict = judge_trace(trace=TRACE, rubric=RUBRIC, client=env.client)
    call = env.transport.calls[0]

    assert (call.kind, call.model, call.temperature) == ("judge", "gemma-4-31b-it", 0.0)
    assert call.response_schema is JudgeResponsePayload
    assert [j.criterion for j in verdict.judgements] == list(CRITERION_ORDER)
    assert (verdict.trace_id, verdict.rubric_version) == ("trace-001", "rag_qa_v1")
    assert (verdict.passed, verdict.from_cache) == (True, False)

    cached = judge_trace(trace=TRACE, rubric=RUBRIC, client=env.client)

    assert (cached.from_cache, cached.judgements) == (True, verdict.judgements)
    assert (len(env.transport.calls), env.limiter.calls) == (1, 1)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [((3, 2, 2), True), ((2, 3, 3), False), ((3, 1, 3), False), ((3, 2, 1), False)],
)
def test_thresholds_and_audit_status_follow_pass_criteria(
    env: Env, scores: Scores3, expected: bool
) -> None:
    _script(env.transport, CRITERION_ORDER, _scores(*scores))
    assert judge_trace(trace=TRACE, rubric=RUBRIC, client=env.client).passed is expected

    det_pass = _det(passed=True)
    result = audit_trace(trace=TRACE, det_result=det_pass, rubric=RUBRIC, client=env.client)

    assert result.status == ("PASS" if expected else "RUBRIC_FAIL")
    assert result.judge_verdict is not None and result.judge_verdict.passed is expected


@pytest.mark.parametrize(
    "criteria",
    [
        (CriterionName.FAITHFULNESS, CriterionName.COMPLETENESS),
        (CriterionName.FAITHFULNESS, CriterionName.FAITHFULNESS, CriterionName.ABSTENTION),
    ],
)
def test_judge_trace_rejects_incomplete_judgements(env: Env, criteria: Criteria) -> None:
    _script(env.transport, criteria, _scores(3, 2, 2))

    with pytest.raises(IncompleteJudgeResponseError):
        judge_trace(trace=TRACE, rubric=RUBRIC, client=env.client)


def test_audit_trace_guards_never_reach_llm(env: Env) -> None:
    det_fail = _det(passed=False)
    result = audit_trace(trace=TRACE, det_result=det_fail, rubric=RUBRIC, client=env.client)

    assert (result.trace_id, result.status) == ("trace-001", "HARD_FAIL")
    assert result.judge_verdict is None and result.det_result == det_fail

    foreign = det_fail.model_copy(update={"trace_id": "trace-999"})

    with pytest.raises(TraceAlignmentError):
        audit_trace(trace=TRACE, det_result=foreign, rubric=RUBRIC, client=env.client)
    assert (env.transport.calls, env.transport.events, env.limiter.calls) == ([], [], 0)
