"""Offline tests for the ``verdicts.jsonl`` artifact written by ``reporter.write_reports``.

Stage 4 (``calibrate --verdicts``) consumes ``JudgeVerdict`` rows, so Stage 5 must
export exactly the judged verdicts and nothing for hard-failed traces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from rag_rubric_miner.reporter import VERDICTS_FILENAME, build_audit_report, write_reports
from rag_rubric_miner.schemas import (
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    DetErrorCode,
    JudgeVerdict,
    ScoreValue,
    TraceAuditResult,
)

RUBRIC_VERSION: Final[str] = "rag_qa_v1"
REASONING: Final[str] = "Grounded reasoning kept long enough for the schema."


def _verdict(trace_id: str, score: ScoreValue) -> JudgeVerdict:
    judgements = [
        CriterionJudgement(criterion=name, reasoning=REASONING, score=score)
        for name in CriterionName
    ]
    return JudgeVerdict(
        trace_id=trace_id,
        rubric_version=RUBRIC_VERSION,
        judgements=judgements,
        passed=score == 3,
    )


def _judged(trace_id: str, score: ScoreValue) -> TraceAuditResult:
    passed = score == 3
    return TraceAuditResult(
        trace_id=trace_id,
        status="PASS" if passed else "RUBRIC_FAIL",
        det_result=DeterministicCheckResult(trace_id=trace_id, passed=True),
        judge_verdict=_verdict(trace_id, score),
    )


def _hard_fail(trace_id: str) -> TraceAuditResult:
    return TraceAuditResult(
        trace_id=trace_id,
        status="HARD_FAIL",
        det_result=DeterministicCheckResult(
            trace_id=trace_id,
            passed=False,
            error_codes=[DetErrorCode.EMPTY_OR_SHORT],
            reasons=["Answer is empty or too short: 0 chars < 10 minimum."],
        ),
    )


def _write_lines(results: tuple[TraceAuditResult, ...], out_dir: Path) -> list[str]:
    report = build_audit_report(results, rubric_version=RUBRIC_VERSION, fail_under_threshold=0.5)
    json_path, _ = write_reports(report, out_dir)
    verdicts_path = json_path.parent / VERDICTS_FILENAME
    return verdicts_path.read_text(encoding="utf-8").splitlines()


def test_verdicts_jsonl_exports_only_judged_traces(tmp_path: Path) -> None:
    results = (_judged("t1", 3), _hard_fail("t2"), _judged("t3", 1))

    lines = _write_lines(results, tmp_path / "out")

    verdicts = [JudgeVerdict.model_validate_json(line) for line in lines]
    assert [verdict.trace_id for verdict in verdicts] == ["t1", "t3"]
    assert [verdict.passed for verdict in verdicts] == [True, False]
    assert [verdict.rubric_version for verdict in verdicts] == [RUBRIC_VERSION, RUBRIC_VERSION]


def test_verdicts_jsonl_is_empty_when_every_trace_hard_fails(tmp_path: Path) -> None:
    lines = _write_lines((_hard_fail("t1"), _hard_fail("t2")), tmp_path / "hard")

    assert lines == []


def test_verdicts_jsonl_is_stable_across_runs(tmp_path: Path) -> None:
    results = (_judged("t1", 2), _judged("t2", 3))

    first = _write_lines(results, tmp_path / "run-a")
    second = _write_lines(results, tmp_path / "run-b")

    assert first == second
    assert all(line.startswith('{"trace_id":"t') for line in first)
