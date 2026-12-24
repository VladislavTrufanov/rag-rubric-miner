"""Offline CLI tests for ``rubric-miner run``: artifacts, gate exit codes, bad input."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner, Result

from conftest import FakeTransport
from rag_rubric_miner import cli
from rag_rubric_miner.cli import app
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.schemas import (
    AuditReport,
    ContextChunk,
    CriterionJudgement,
    CriterionName,
    DetErrorCode,
    JudgeResponsePayload,
    RagTrace,
    ScoreValue,
)

RUBRIC_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "configs" / "rubrics" / "rag_qa_v1.yaml"
)
REASONING: Final[str] = "Evidence is quoted from doc_a and supports the claim."
GOOD_ANSWER: Final[str] = "Refunds are accepted within 30 days [doc_a]."
CITATION_FREE_ANSWER: Final[str] = "Refunds are accepted within 30 days."

runner = CliRunner()


def _trace(trace_id: str, answer: str) -> RagTrace:
    return RagTrace(
        trace_id=trace_id,
        question=f"What is the refund window ({trace_id})?",
        retrieved_contexts=[ContextChunk(doc_id="doc_a", text="Refunds accepted in 30 days.")],
        model_answer=answer,
    )


def _write_jsonl(path: Path, models: Sequence[BaseModel]) -> Path:
    path.write_text("\n".join(model.model_dump_json() for model in models) + "\n", encoding="utf-8")
    return path


def _judge_json(*scores: ScoreValue) -> str:
    return JudgeResponsePayload(
        judgements=[
            CriterionJudgement(criterion=name, reasoning=REASONING, score=score)
            for name, score in zip(CriterionName, scores, strict=True)
        ]
    ).model_dump_json()


def _invoke(*args: str) -> Result:
    return runner.invoke(app, list(args))


def _run_audit(trace_file: Path, out_dir: Path, *extra: str) -> Result:
    return _invoke(
        "run", str(trace_file), "--rubric", str(RUBRIC_PATH), "--out-dir", str(out_dir), *extra
    )


@pytest.fixture
def wired_client(llm_client: LlmClient, monkeypatch: pytest.MonkeyPatch) -> LlmClient:
    """Route ``cli.default_client_factory`` to the offline ``llm_client`` fixture."""
    monkeypatch.setattr(cli, "default_client_factory", lambda: llm_client)
    return llm_client


def test_run_writes_artifacts_for_mixed_traces(
    tmp_path: Path, fake_transport: FakeTransport, wired_client: LlmClient
) -> None:
    traces = [
        _trace("t-pass", GOOD_ANSWER),
        _trace("t-hard", "   "),
        _trace("t-rubric", GOOD_ANSWER),
    ]
    fake_transport.judge_outputs.extend([_judge_json(3, 3, 3), _judge_json(2, 3, 3)])
    fake_transport.embed_outputs.extend([[1.0, 0.0], [0.0, 1.0]])
    trace_file = _write_jsonl(tmp_path / "traces.jsonl", traces)
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir, "--fail-under", "0.3")

    assert result.exit_code == 0
    raw = (out_dir / "report.json").read_text(encoding="utf-8")
    report = AuditReport.model_validate_json(raw)
    assert (report.total_traces, report.pass_count) == (3, 1)
    assert (report.hard_fail_count, report.rubric_fail_count) == (1, 1)
    assert report.pass_rate == pytest.approx(1 / 3)
    assert report.gate_passed is True
    assert [call.kind for call in fake_transport.calls].count("judge") == 2
    assert [cluster.title for cluster in report.clusters] == [
        "Empty or short answers",
        "Unsupported claims",
    ]
    assert report.clusters[0].sample_trace_ids == ["t-hard"]
    markdown = (out_dir / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("# RAG Rubric Miner Audit Report")
    assert "- **Gate status:** **PASS**" in markdown
    assert "| Total traces | 3 |" in markdown and "| Pass rate | 33.33% |" in markdown
    assert "- **Recommended fix:** Reject empty output." in markdown
    assert "traces=3" in result.output and "gate=PASS" in result.output


@pytest.mark.parametrize(("fail_under", "expected_exit"), [("0.5", 0), ("0.51", 1), ("0.9", 1)])
def test_run_gate_boundary_matches_threshold(
    tmp_path: Path,
    fake_transport: FakeTransport,
    wired_client: LlmClient,
    fail_under: str,
    expected_exit: int,
) -> None:
    fake_transport.judge_outputs.append(_judge_json(3, 3, 3))
    fake_transport.embed_outputs.append([1.0, 0.0])
    traces = [_trace("t-pass", GOOD_ANSWER), _trace("t-hard", "")]
    trace_file = _write_jsonl(tmp_path / "traces.jsonl", traces)
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir, "--fail-under", fail_under)

    assert result.exit_code == expected_exit
    report = AuditReport.model_validate_json((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report.gate_passed is (expected_exit == 0)
    assert ("gate=FAIL" in result.output) is (expected_exit == 1)


@pytest.mark.parametrize("raw", ["", "\n\n", "   \n  \n"])
def test_run_empty_jsonl_never_builds_a_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    built: list[str] = []

    def _forbidden() -> LlmClient:
        built.append("built")
        raise AssertionError("empty input must not build a GenAI client")

    monkeypatch.setattr(cli, "default_client_factory", _forbidden)
    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(raw, encoding="utf-8")
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir)

    assert built == []
    assert result.exit_code == 1
    report = AuditReport.model_validate_json((out_dir / "report.json").read_text(encoding="utf-8"))
    assert (report.total_traces, report.pass_rate, report.gate_passed) == (0, 0.0, False)
    assert report.clusters == []
    assert "_No failure clusters were mined._" in (out_dir / "report.md").read_text("utf-8")


@pytest.mark.parametrize(
    "raw",
    ["{not json\n", '{"trace_id": "t1"}\n', "[1, 2, 3]\n"],
    ids=["broken-json", "missing-fields", "not-an-object"],
)
def test_run_rejects_malformed_trace_lines(tmp_path: Path, raw: str) -> None:
    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(raw, encoding="utf-8")
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir)

    assert result.exit_code == 2
    assert "traces line 1" in result.output
    assert not (out_dir / "report.json").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--fail-under", "1.5"],
        ["--fail-under", "-0.1"],
        ["--distance-threshold", "0.0"],
        ["--distance-threshold", "-1"],
    ],
)
def test_run_rejects_invalid_arguments(tmp_path: Path, extra: list[str]) -> None:
    trace_file = _write_jsonl(tmp_path / "traces.jsonl", [_trace("t1", GOOD_ANSWER)])
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir, *extra)

    assert result.exit_code == 2
    assert not (out_dir / "report.json").exists()


def test_run_require_citations_flags_missing_citation(
    tmp_path: Path, fake_transport: FakeTransport, wired_client: LlmClient
) -> None:
    fake_transport.embed_outputs.append([1.0, 0.0])
    trace_file = _write_jsonl(tmp_path / "traces.jsonl", [_trace("t1", CITATION_FREE_ANSWER)])
    out_dir = tmp_path / "out"

    result = _run_audit(trace_file, out_dir, "--require-citations")

    assert result.exit_code == 1
    assert [call.kind for call in fake_transport.calls] == ["embed"]
    report = AuditReport.model_validate_json((out_dir / "report.json").read_text(encoding="utf-8"))
    assert (report.hard_fail_count, report.pass_rate) == (1, 0.0)
    assert report.results[0].det_result.error_codes == [DetErrorCode.INVALID_CITATION]
    assert [cluster.title for cluster in report.clusters] == ["Broken citations"]
