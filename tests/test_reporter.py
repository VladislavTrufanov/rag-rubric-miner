"""Offline tests for Stage 5 (``reporter.py``): audit aggregation and artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

import pytest

from rag_rubric_miner.reporter import (
    MAX_INLINE_CHARS,
    REPORT_JSON_FILENAME,
    REPORT_MD_FILENAME,
    TOP_CLUSTERS_IN_MARKDOWN,
    ReportError,
    ReportWriteError,
    build_audit_report,
    render_markdown_report,
    write_reports,
)
from rag_rubric_miner.schemas import (
    AuditReport,
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    DetErrorCode,
    FailureCluster,
    JudgeVerdict,
    ScoreValue,
    TraceAuditResult,
)

RUBRIC_VERSION: Final[str] = "rag_qa_v1"
REASONING: Final[str] = "Grounded reasoning kept long enough for the schema."
EMPTY_REASON: Final[str] = "Answer is empty or too short: 0 chars < 10 minimum."
Status = Literal["PASS", "HARD_FAIL", "RUBRIC_FAIL"]


def _det(trace_id: str, *, passed: bool) -> DeterministicCheckResult:
    if passed:
        return DeterministicCheckResult(trace_id=trace_id, passed=True)
    return DeterministicCheckResult(
        trace_id=trace_id,
        passed=False,
        error_codes=[DetErrorCode.EMPTY_OR_SHORT],
        reasons=[EMPTY_REASON],
    )


def _judgements(score: ScoreValue) -> list[CriterionJudgement]:
    return [
        CriterionJudgement(criterion=name, reasoning=REASONING, score=score)
        for name in CriterionName
    ]


def _result(trace_id: str, status: Status) -> TraceAuditResult:
    if status == "HARD_FAIL":
        return TraceAuditResult(
            trace_id=trace_id, status=status, det_result=_det(trace_id, passed=False)
        )
    judge_passed = status == "PASS"
    return TraceAuditResult(
        trace_id=trace_id,
        status=status,
        det_result=_det(trace_id, passed=True),
        judge_verdict=JudgeVerdict(
            trace_id=trace_id,
            rubric_version=RUBRIC_VERSION,
            judgements=_judgements(3 if judge_passed else 1),
            passed=judge_passed,
        ),
    )


def _cluster(
    cluster_id: int,
    *,
    size: int,
    title: str = "Broken citations",
    critiques: Sequence[str] = ("[INVALID_CITATION] cites doc_9.",),
) -> FailureCluster:
    return FailureCluster(
        cluster_id=cluster_id,
        title=title,
        summary=f"{size} failure(s) dominated by 'INVALID_CITATION'. Cites unretrieved docs.",
        recommended_fix="Validate cited doc ids.",
        size=size,
        sample_trace_ids=[f"t-{cluster_id}-{index}" for index in range(min(size, 3))],
        representative_critiques=list(critiques),
    )


RESULTS: Final[tuple[TraceAuditResult, ...]] = (
    _result("t1", "PASS"),
    _result("t2", "PASS"),
    _result("t3", "HARD_FAIL"),
    _result("t4", "RUBRIC_FAIL"),
)
FAILING: Final[tuple[TraceAuditResult, ...]] = (RESULTS[2], RESULTS[3])


@pytest.mark.parametrize(("threshold", "expected_gate"), [(0.5, True), (0.51, False)])
def test_build_audit_report_counts_and_gate(threshold: float, expected_gate: bool) -> None:
    report = build_audit_report(
        RESULTS,
        [_cluster(0, size=1)],
        rubric_version=RUBRIC_VERSION,
        fail_under_threshold=threshold,
    )

    assert (report.total_traces, report.pass_count) == (4, 2)
    assert (report.hard_fail_count, report.rubric_fail_count) == (1, 1)
    assert report.pass_rate == pytest.approx(0.5)
    assert (report.fail_under_threshold, report.gate_passed) == (threshold, expected_gate)
    assert [result.trace_id for result in report.results] == ["t1", "t2", "t3", "t4"]
    assert [cluster.cluster_id for cluster in report.clusters] == [0]


def test_zero_threshold_gate_edge_cases() -> None:
    empty = build_audit_report((), rubric_version=RUBRIC_VERSION, fail_under_threshold=0.0)
    failing = build_audit_report(FAILING, rubric_version=RUBRIC_VERSION, fail_under_threshold=0.0)

    assert (empty.total_traces, empty.pass_rate, empty.gate_passed) == (0, 0.0, False)
    assert empty.clusters == []
    assert "_No failure clusters were mined._" in render_markdown_report(empty)
    assert (failing.pass_rate, failing.gate_passed) == (0.0, True)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_threshold_is_rejected(threshold: float) -> None:
    with pytest.raises(ValueError):
        build_audit_report(RESULTS, rubric_version=RUBRIC_VERSION, fail_under_threshold=threshold)


def test_clusters_are_sorted_by_size_then_id_without_mutating_input() -> None:
    clusters = [_cluster(2, size=1), _cluster(3, size=5), _cluster(1, size=5)]

    report = build_audit_report(
        RESULTS, clusters, rubric_version=RUBRIC_VERSION, fail_under_threshold=0.5
    )

    assert [cluster.cluster_id for cluster in report.clusters] == [1, 3, 2]
    assert [cluster.cluster_id for cluster in clusters] == [2, 3, 1]


@pytest.mark.parametrize(("threshold", "label"), [(0.5, "PASS"), (0.6, "FAIL")])
def test_markdown_reports_metrics_gate_and_clusters(threshold: float, label: str) -> None:
    report = build_audit_report(
        RESULTS,
        [_cluster(0, size=2)],
        rubric_version=RUBRIC_VERSION,
        fail_under_threshold=threshold,
    )

    markdown = render_markdown_report(report)

    assert markdown.startswith("# RAG Rubric Miner Audit Report")
    assert f"- **Gate status:** **{label}**" in markdown
    assert "| Total traces | 4 |" in markdown
    assert "| Passed | 2 |" in markdown
    assert "| Hard fails (Stage 1) | 1 |" in markdown
    assert "| Rubric fails (Stage 2) | 1 |" in markdown
    assert "| Pass rate | 50.00% |" in markdown
    assert "## Failure clusters (1)" in markdown
    assert "### 1. Broken citations (2 failure(s))" in markdown
    assert "- **Recommended fix:** Validate cited doc ids." in markdown
    assert "  - [INVALID_CITATION] cites doc_9." in markdown
    assert markdown.endswith("\n") and not markdown.endswith("\n\n")


def test_markdown_truncates_clusters_beyond_top_limit() -> None:
    clusters = [_cluster(index, size=1) for index in range(TOP_CLUSTERS_IN_MARKDOWN + 2)]

    markdown = render_markdown_report(
        build_audit_report(
            RESULTS, clusters, rubric_version=RUBRIC_VERSION, fail_under_threshold=0.5
        )
    )

    assert markdown.count("### ") == TOP_CLUSTERS_IN_MARKDOWN
    assert f"_... and 2 more cluster(s) not shown (see {REPORT_JSON_FILENAME})._" in markdown


def test_markdown_sanitises_newlines_pipes_backticks_and_long_text() -> None:
    critique = "line one\nline two | pipe `tick` " + "x" * (MAX_INLINE_CHARS + 50)
    cluster = _cluster(0, size=1, title="Title | with `tick`\nnewline", critiques=[critique])

    markdown = render_markdown_report(
        build_audit_report(RESULTS, [cluster], rubric_version="v1|beta", fail_under_threshold=0.5)
    )
    lines = markdown.splitlines()

    assert "- **Rubric version:** v1\\|beta" in lines
    assert "### 1. Title | with 'tick' newline (1 failure(s))" in lines
    critique_lines = [line for line in lines if line.startswith("  - line one")]
    assert len(critique_lines) == 1
    assert "`" not in critique_lines[0]
    assert critique_lines[0].endswith("...")
    assert len(critique_lines[0]) <= MAX_INLINE_CHARS + len("  - ")


def test_write_reports_writes_both_artifacts(tmp_path: Path) -> None:
    report = build_audit_report(
        RESULTS, [_cluster(0, size=2)], rubric_version=RUBRIC_VERSION, fail_under_threshold=0.5
    )
    out_dir = tmp_path / "nested" / "out"

    json_path, markdown_path = write_reports(report, out_dir)

    assert (json_path, markdown_path) == (
        out_dir / REPORT_JSON_FILENAME,
        out_dir / REPORT_MD_FILENAME,
    )
    raw = json_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw.splitlines()[1] == '  "rubric_version": "rag_qa_v1",'
    assert '  "total_traces": 4,' in raw
    assert AuditReport.model_validate_json(raw) == report
    assert markdown_path.read_text(encoding="utf-8") == render_markdown_report(report)


def test_write_reports_wraps_os_errors(tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    report = build_audit_report(RESULTS, rubric_version=RUBRIC_VERSION, fail_under_threshold=0.5)

    with pytest.raises(ReportWriteError) as excinfo:
        write_reports(report, blocker)

    assert isinstance(excinfo.value, ReportError)
    assert str(blocker) in str(excinfo.value)
