"""Offline tests for Stage 4 calibration metrics and trace alignment."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import pytest

from rag_rubric_miner.calibration import (
    CalibrationAlignmentError,
    Disagreement,
    RubricVersionMismatchError,
    align_pairs,
    binary_macro_f1,
    evaluate_calibration,
    human_passes,
    quadratic_weighted_kappa,
    qwk_by_criterion,
    spearman_rho,
    top_disagreements,
)
from rag_rubric_miner.schemas import CriterionName, HumanAnnotation, JudgeVerdict

RUBRIC_VERSION: Final[str] = "rag_qa_v1"
REASONING: Final[str] = "Human reference rationale kept long enough for the schema."
NAMES: Final[tuple[CriterionName, ...]] = tuple(CriterionName)
MINIMUMS: Final[dict[CriterionName, int]] = dict.fromkeys(CriterionName, 2)
RELAXED: Final[dict[CriterionName, int]] = MINIMUMS | {CriterionName.FAITHFULNESS: 1}
RankMetric = Callable[[Sequence[int], Sequence[int]], float]
Pair = tuple[HumanAnnotation, JudgeVerdict]


def _annotation(trace_id: str, *scores: int) -> HumanAnnotation:
    scores_by_name = dict(zip([n.value for n in NAMES], scores, strict=True))
    payload = {"trace_id": trace_id, "annotator_id": "annotator-1", "scores": scores_by_name}
    return HumanAnnotation.model_validate(payload)


def _verdict(trace_id: str, *scores: int, version: str = RUBRIC_VERSION) -> JudgeVerdict:
    """Schema-valid verdict whose ``passed`` flag follows the MINIMUMS rule, like the judge."""
    by_name = dict(zip(NAMES, scores, strict=True))
    judgements = [
        {"criterion": n.value, "reasoning": REASONING, "score": by_name[n]} for n in NAMES
    ]
    payload: dict[str, object] = {"trace_id": trace_id, "rubric_version": version}
    payload["passed"] = all(by_name[n] >= MINIMUMS[n] for n in NAMES)
    payload["judgements"] = judgements
    return JudgeVerdict.model_validate(payload)


def _pair(trace_id: str, human: Sequence[int], judge: Sequence[int]) -> Pair:
    return _annotation(trace_id, *human), _verdict(trace_id, *judge)


BOUNDARY_PAIRS: Final[list[Pair]] = [
    _pair("t1", (3, 3, 1), (3, 3, 1)),
    _pair("t2", (3, 3, 1), (3, 3, 3)),
    _pair("t3", (3, 3, 3), (3, 3, 3)),
    _pair("t4", (3, 3, 3), (3, 3, 1)),
]
GAPPED_PAIRS: Final[list[Pair]] = [
    _pair("t1", (3, 3, 3), (3, 3, 3)),
    _pair("t2", (3, 3, 3), (1, 1, 3)),
    _pair("t3", (2, 2, 2), (2, 2, 3)),
    _pair("t4", (3, 1, 1), (1, 3, 1)),
    _pair("t5", (1, 1, 1), (1, 2, 1)),
]
PERFECT_PAIRS: Final[list[Pair]] = [
    _pair("t1", (3, 3, 3), (3, 3, 3)),
    _pair("t2", (2, 2, 1), (2, 2, 1)),
    _pair("t3", (1, 3, 2), (1, 3, 2)),
]
INVERTED_PAIRS: Final[list[Pair]] = [
    _pair("t1", (1, 1, 1), (3, 3, 3)),
    _pair("t2", (2, 2, 2), (2, 2, 2)),
    _pair("t3", (3, 3, 3), (1, 1, 1)),
]


def test_align_pairs_matches_traces_in_annotation_order() -> None:
    annotations = [_annotation("t1", 3, 3, 3), _annotation("t2", 3, 3, 3)]
    verdicts = [_verdict("t2", 3, 3, 3), _verdict("t1", 3, 3, 3)]
    pairs = align_pairs(annotations, verdicts, rubric_version=RUBRIC_VERSION)
    assert [a.trace_id for a, _ in pairs] == [v.trace_id for _, v in pairs] == ["t1", "t2"]


@pytest.mark.parametrize(
    ("annotated", "judged", "fragment"),
    [
        ("t1 t1", "t1", "duplicate annotation trace_ids"),
        ("t1", "t1 t1", "duplicate judge trace_ids"),
        ("t1 t2", "t1", "unjudged=['t2']"),
        ("t1", "t1 t3", "unannotated=['t3']"),
        ("", "", "at least one aligned trace"),
    ],
)
def test_align_pairs_rejects_misaligned_sets(annotated: str, judged: str, fragment: str) -> None:
    annotations = [_annotation(tid, 3, 3, 3) for tid in annotated.split()]
    verdicts = [_verdict(tid, 3, 3, 3) for tid in judged.split()]
    with pytest.raises(CalibrationAlignmentError, match=re.escape(fragment)):
        align_pairs(annotations, verdicts, rubric_version=RUBRIC_VERSION)


@pytest.mark.parametrize("version", ["rag_qa_v2", "RAG_QA_V1"])
def test_align_pairs_rejects_rubric_version_mismatch(version: str) -> None:
    verdicts = [_verdict("t1", 3, 3, 3, version=version)]
    with pytest.raises(RubricVersionMismatchError, match="rubric_version"):
        align_pairs([_annotation("t1", 3, 3, 3)], verdicts, rubric_version=RUBRIC_VERSION)


@pytest.mark.parametrize(
    ("metric", "human", "judge", "expected"),
    [
        (quadratic_weighted_kappa, [3, 3, 2, 1, 2, 3], [3, 2, 2, 1, 3, 3], 0.7),
        (quadratic_weighted_kappa, [1, 1, 3, 3], [1, 3, 3, 1], 0.0),
        (quadratic_weighted_kappa, [1, 2, 3], [3, 2, 1], -1.0),
        (quadratic_weighted_kappa, [2, 2, 2], [2, 2, 2], 1.0),
        (quadratic_weighted_kappa, [2, 2, 2], [3, 3, 3], 0.0),
        (spearman_rho, [1, 2, 3, 1, 2, 3], [3, 2, 1, 3, 2, 1], -1.0),
        (spearman_rho, [1, 2, 2, 3], [1, 1, 2, 3], 5 / 6),
        (spearman_rho, [2, 2, 2], [2, 2, 2], 1.0),
        (spearman_rho, [2, 2, 2], [3, 3, 3], 0.0),
    ],
)
def test_rank_agreement_values_are_finite(
    metric: RankMetric, human: list[int], judge: list[int], expected: float
) -> None:
    result = metric(human, judge)
    assert not math.isnan(result)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("human", "judge", "expected"),
    [
        ([True, True, True], [False, False, False], 0.0),
        ([True, True, False, False], [True, False, False, False], 11 / 15),
        ([False, False, True, True], [False, True, True, False], 0.5),
    ],
)
def test_binary_macro_f1(human: list[bool], judge: list[bool], expected: float) -> None:
    assert binary_macro_f1(human, judge) == pytest.approx(expected)


@pytest.mark.parametrize(("human", "judge"), [([1, 2], [1]), ([], [])])
def test_metrics_reject_unaligned_vectors(human: list[int], judge: list[int]) -> None:
    with pytest.raises(CalibrationAlignmentError, match="unaligned vectors"):
        quadratic_weighted_kappa(human, judge)
    with pytest.raises(CalibrationAlignmentError, match="unaligned vectors"):
        spearman_rho(human, judge)
    with pytest.raises(CalibrationAlignmentError, match="unaligned vectors"):
        binary_macro_f1([bool(v) for v in human], [bool(v) for v in judge])


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [(PERFECT_PAIRS, (1.0, 1.0, 1.0, True)), (INVERTED_PAIRS, (-1.0, -1.0, 0.25, False))],
)
def test_evaluate_calibration_scores_agreement(
    pairs: list[Pair], expected: tuple[float, float, float, bool]
) -> None:
    report = evaluate_calibration(pairs, rubric_version=RUBRIC_VERSION, minimums=MINIMUMS)
    assert report.sample_size == len(pairs) == 3
    assert report.rubric_version == RUBRIC_VERSION
    assert list(report.qwk_by_criterion) == list(qwk_by_criterion(pairs)) == list(CriterionName)
    assert report.mean_qwk == pytest.approx(expected[0])
    assert report.spearman_rho == pytest.approx(expected[1])
    assert report.binary_macro_f1 == pytest.approx(expected[2])
    assert report.meets_target is expected[3]


@pytest.mark.parametrize(("target", "expected"), [(2 / 3, True), (0.75, False)])
def test_evaluate_calibration_threshold_boundary(
    target: float, expected: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="rag_rubric_miner.calibration"):
        report = evaluate_calibration(
            BOUNDARY_PAIRS, rubric_version=RUBRIC_VERSION, minimums=MINIMUMS, target_qwk=target
        )
    assert report.mean_qwk == pytest.approx(2 / 3)
    assert report.binary_macro_f1 == pytest.approx(0.5)
    assert report.meets_target is expected
    assert "mean_qwk=0.667" in caplog.text
    assert f"meets_target={expected}" in caplog.text


def _broken_pair(case: str) -> Pair:
    annotation, verdict = _pair("t1", (3, 3, 3), (3, 3, 3))
    if case == "human_criteria":
        partial = HumanAnnotation.model_construct(trace_id="t1", annotator_id="a", scores={})
        return partial, verdict
    half = verdict.judgements[:1]
    duplicated = JudgeVerdict.model_construct(
        trace_id="t1", rubric_version=RUBRIC_VERSION, passed=True, judgements=half
    )
    return annotation, duplicated


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("human_criteria", "must score exactly"),
        ("judge_criteria", "must score exactly"),
        ("empty", "at least one aligned pair"),
    ],
)
def test_evaluate_calibration_rejects_malformed_pairs(case: str, fragment: str) -> None:
    pairs = [] if case == "empty" else [_broken_pair(case)]
    with pytest.raises(CalibrationAlignmentError, match=re.escape(fragment)):
        evaluate_calibration(pairs, rubric_version=RUBRIC_VERSION, minimums=MINIMUMS)


@pytest.mark.parametrize(
    ("scores", "minimums", "expected"),
    [
        ((2, 3, 1), MINIMUMS, False),
        ((1, 3, 3), RELAXED, True),
        ((1, 1, 3), RELAXED, False),
    ],
)
def test_human_passes_applies_per_criterion_minimums(
    scores: tuple[int, int, int], minimums: Mapping[CriterionName, int], expected: bool
) -> None:
    assert human_passes(_annotation("t1", *scores), minimums=minimums) is expected


@pytest.mark.parametrize(
    ("top_n", "expected"),
    [(0, []), (1, [("t2", 4)]), (10, [("t2", 4), ("t4", 4), ("t3", 1), ("t5", 1)])],
)
def test_top_disagreements_ranks_by_gap(top_n: int, expected: list[tuple[str, int]]) -> None:
    ranked = top_disagreements(GAPPED_PAIRS, top_n=top_n)
    assert [(item.trace_id, item.total_gap) for item in ranked] == expected
    assert all(isinstance(item, Disagreement) for item in ranked)
    assert top_disagreements([_pair("t1", (3, 3, 3), (3, 3, 3))]) == []
    with pytest.raises(ValueError, match="non-negative"):
        top_disagreements(GAPPED_PAIRS, top_n=-1)
