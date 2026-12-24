"""Offline CLI tests for ``rubric-miner calibrate``: QWK gate, top-N, misaligned input."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner, Result

from rag_rubric_miner.cli import app
from rag_rubric_miner.schemas import (
    CriterionJudgement,
    CriterionName,
    HumanAnnotation,
    JudgeVerdict,
    ScoreValue,
)

RUBRIC_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "configs" / "rubrics" / "rag_qa_v1.yaml"
)
RUBRIC_VERSION: Final[str] = "rag_qa_v1"
REASONING: Final[str] = "Evidence is quoted from doc_a and supports the claim."
ScoreRow = tuple[ScoreValue, ScoreValue, ScoreValue]
PairPaths = tuple[Path, Path]
MINIMUMS: Final[ScoreRow] = (3, 2, 2)
IDS: Final[tuple[str, ...]] = ("t1", "t2", "t3", "t4")
AGREEING: Final[tuple[ScoreRow, ...]] = ((3, 3, 3), (3, 2, 2), (2, 1, 2), (1, 1, 1))
INVERTED_JUDGE: Final[tuple[ScoreRow, ...]] = ((3, 3, 3), (1, 1, 1), (2, 2, 2))
INVERTED_HUMAN: Final[tuple[ScoreRow, ...]] = ((1, 1, 1), (3, 3, 3), (2, 2, 2))

runner = CliRunner()


def _write_jsonl(path: Path, models: Sequence[BaseModel]) -> Path:
    path.write_text("\n".join(model.model_dump_json() for model in models) + "\n", encoding="utf-8")
    return path


def _verdict(trace_id: str, scores: ScoreRow, *, version: str = RUBRIC_VERSION) -> JudgeVerdict:
    judgements = [
        CriterionJudgement(criterion=name, reasoning=REASONING, score=score)
        for name, score in zip(CriterionName, scores, strict=True)
    ]
    passed = all(score >= minimum for score, minimum in zip(scores, MINIMUMS, strict=True))
    return JudgeVerdict(
        trace_id=trace_id, rubric_version=version, judgements=judgements, passed=passed
    )


def _annotation(trace_id: str, scores: ScoreRow) -> HumanAnnotation:
    return HumanAnnotation(
        trace_id=trace_id,
        annotator_id="annotator-1",
        scores=dict(zip(CriterionName, scores, strict=True)),
    )


def _invoke(*args: str) -> Result:
    return runner.invoke(app, list(args))


def _calibrate(paths: PairPaths, *extra: str) -> Result:
    return _invoke(
        "calibrate",
        "--verdicts",
        str(paths[0]),
        "--annotations",
        str(paths[1]),
        "--rubric",
        str(RUBRIC_PATH),
        *extra,
    )


def _calibration_files(
    tmp_path: Path, judge_rows: Sequence[ScoreRow], human_rows: Sequence[ScoreRow]
) -> PairPaths:
    verdicts = [_verdict(IDS[i], row) for i, row in enumerate(judge_rows)]
    annotations = [_annotation(IDS[i], row) for i, row in enumerate(human_rows)]
    return (
        _write_jsonl(tmp_path / "verdicts.jsonl", verdicts),
        _write_jsonl(tmp_path / "annotations.jsonl", annotations),
    )


def test_calibrate_exits_zero_when_target_met(tmp_path: Path) -> None:
    paths = _calibration_files(tmp_path, AGREEING, AGREEING)

    result = _calibrate(paths)

    assert result.exit_code == 0
    assert "sample_size=4" in result.output
    assert "mean_qwk=1.000 target_qwk=0.750" in result.output
    assert "result=PASS" in result.output
    assert "Top disagreements (0):" in result.output


def test_calibrate_exits_one_when_target_missed(tmp_path: Path) -> None:
    paths = _calibration_files(tmp_path, INVERTED_JUDGE, INVERTED_HUMAN)

    result = _calibrate(paths)

    assert result.exit_code == 1
    assert "result=FAIL" in result.output
    assert "  - t1: gap=6 human=1/1/1 judge=3/3/3" in result.output
    assert "  - t2: gap=6 human=3/3/3 judge=1/1/1" in result.output


@pytest.mark.parametrize(("top_n", "expected_rows"), [(0, 0), (1, 1), (3, 2)])
def test_calibrate_top_n_limits_printed_disagreements(
    tmp_path: Path, top_n: int, expected_rows: int
) -> None:
    paths = _calibration_files(tmp_path, INVERTED_JUDGE, INVERTED_HUMAN)

    result = _calibrate(paths, "--top-n", str(top_n))

    assert result.exit_code == 1
    rows = [line for line in result.output.splitlines() if " gap=" in line]
    assert len(rows) == expected_rows


def test_calibrate_rejects_misaligned_inputs(tmp_path: Path) -> None:
    verdicts = [_verdict(IDS[i], row) for i, row in enumerate(INVERTED_JUDGE)]
    annotations = [_annotation(IDS[i], row) for i, row in enumerate(INVERTED_HUMAN)]
    mismatched = [_verdict("t1", INVERTED_JUDGE[0], version="rag_qa_v0"), *verdicts[1:]]
    cases = [
        (verdicts, annotations[:-1], "unannotated="),
        ([*verdicts, verdicts[0]], annotations, "duplicate"),
        (mismatched, annotations, "rubric_version"),
        ([], [], "at least one aligned trace"),
    ]

    for index, (judged, annotated, fragment) in enumerate(cases):
        case_dir = tmp_path / f"case-{index}"
        case_dir.mkdir()
        paths = (
            _write_jsonl(case_dir / "verdicts.jsonl", judged),
            _write_jsonl(case_dir / "annotations.jsonl", annotated),
        )
        result = _calibrate(paths)
        assert result.exit_code == 2, fragment
        assert fragment in result.output
