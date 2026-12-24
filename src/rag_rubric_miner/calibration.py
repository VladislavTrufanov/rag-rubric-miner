"""Stage 4: calibrate the judge against human annotations (QWK / Spearman / macro-F1)."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from rag_rubric_miner.judge import CRITERION_ORDER, passes_thresholds
from rag_rubric_miner.schemas import (
    CalibrationReport,
    CriterionJudgement,
    CriterionName,
    HumanAnnotation,
    JudgeVerdict,
    ScoreValue,
)

logger = logging.getLogger(__name__)

DEFAULT_TARGET_QWK: Final[float] = 0.75
DEFAULT_TOP_DISAGREEMENTS: Final[int] = 10
HUMAN_REASONING: Final[str] = "human annotation score"
_ALL_CRITERIA: Final[frozenset[CriterionName]] = frozenset(CriterionName)
_LABELS: Final[str] = ", ".join(name.value for name in CRITERION_ORDER)
AlignedPair = tuple[HumanAnnotation, JudgeVerdict]
ScoreRow = list[ScoreValue]


class CalibrationError(RuntimeError):
    """Base class for every Stage 4 failure."""


class CalibrationAlignmentError(CalibrationError):
    """Annotations and verdicts do not describe the same rubric-scored traces."""


class RubricVersionMismatchError(CalibrationAlignmentError):
    """A verdict was produced under a rubric version other than the expected one."""


class Disagreement(NamedTuple):
    """A trace ranked by how far the judge deviates from the human reference."""

    trace_id: str
    total_gap: int
    annotation: HumanAnnotation
    verdict: JudgeVerdict


def _require_unique(trace_ids: Sequence[str], *, source: str) -> None:
    duplicates = sorted(tid for tid, count in Counter(trace_ids).items() if count > 1)
    if duplicates:
        raise CalibrationAlignmentError(f"duplicate {source} trace_ids: {duplicates}")


def _require_criteria(names: Sequence[CriterionName], *, context: str) -> None:
    if len(names) != len(CRITERION_ORDER) or set(names) != _ALL_CRITERIA:
        raise CalibrationAlignmentError(f"{context} must score exactly [{_LABELS}]")


def _require_rubric_version(verdicts: Sequence[JudgeVerdict], rubric_version: str) -> None:
    for verdict in verdicts:
        if verdict.rubric_version != rubric_version:
            raise RubricVersionMismatchError(
                f"{verdict.trace_id!r} has rubric_version {verdict.rubric_version!r}, "
                f"expected {rubric_version!r}"
            )


def align_pairs(
    annotations: Sequence[HumanAnnotation],
    verdicts: Sequence[JudgeVerdict],
    *,
    rubric_version: str,
) -> list[AlignedPair]:
    """Pair annotations with verdicts by trace_id; order follows ``annotations``."""
    _require_unique([annotation.trace_id for annotation in annotations], source="annotation")
    _require_unique([verdict.trace_id for verdict in verdicts], source="judge")
    annotated = {annotation.trace_id for annotation in annotations}
    judged = {verdict.trace_id for verdict in verdicts}
    if annotated != judged:
        raise CalibrationAlignmentError(
            f"trace_id mismatch: unjudged={sorted(annotated - judged)}, "
            f"unannotated={sorted(judged - annotated)}"
        )
    if not annotations:
        raise CalibrationAlignmentError("calibration needs at least one aligned trace")
    _require_rubric_version(verdicts, rubric_version)
    by_trace = {verdict.trace_id: verdict for verdict in verdicts}
    logger.info("Aligned %d traces against rubric_version=%s", len(annotations), rubric_version)
    return [(annotation, by_trace[annotation.trace_id]) for annotation in annotations]


def _average_ranks(values: Sequence[int]) -> list[float]:
    """Map ordinal scores to 1-based ranks, averaging ties (scipy-free Spearman)."""
    ordered = sorted(values)
    mirrored = ordered[::-1]
    last = len(ordered) - 1
    return [(ordered.index(v) + last - mirrored.index(v)) / 2.0 + 1.0 for v in values]


def _check_vectors(human: Sequence[int], judge: Sequence[int]) -> None:
    if not human or len(human) != len(judge):
        raise CalibrationAlignmentError(f"unaligned vectors: {len(human)} vs {len(judge)}")


def _degenerate_score(human: Sequence[int], judge: Sequence[int]) -> float:
    """Undefined agreement statistics score 1.0 only when both vectors are identical."""
    return 1.0 if list(human) == list(judge) else 0.0


def quadratic_weighted_kappa(human: Sequence[int], judge: Sequence[int]) -> float:
    """Quadratic weighted kappa; constant inputs collapse to 1.0 (equal) or 0.0."""
    _check_vectors(human, judge)
    if len(set(human)) == 1 and len(set(judge)) == 1:
        return _degenerate_score(human, judge)
    return max(-1.0, min(1.0, float(cohen_kappa_score(human, judge, weights="quadratic"))))


def spearman_rho(human: Sequence[int], judge: Sequence[int]) -> float:
    """Spearman rho over averaged ranks; constant inputs collapse to 1.0 or 0.0."""
    _check_vectors(human, judge)
    human_ranks = np.asarray(_average_ranks(human), dtype=np.float64)
    judge_ranks = np.asarray(_average_ranks(judge), dtype=np.float64)
    human_centered = human_ranks - human_ranks.mean()
    judge_centered = judge_ranks - judge_ranks.mean()
    denominator = float(np.sqrt((human_centered**2).sum() * (judge_centered**2).sum()))
    if denominator == 0.0:
        return _degenerate_score(human, judge)
    return max(-1.0, min(1.0, float((human_centered * judge_centered).sum()) / denominator))


def binary_macro_f1(human_passed: Sequence[bool], judge_passed: Sequence[bool]) -> float:
    """Macro-F1 over pass/fail outcomes with ``zero_division=0.0``."""
    _check_vectors(human_passed, judge_passed)
    return float(f1_score(human_passed, judge_passed, average="macro", zero_division=0.0))


def _score_matrix(pairs: Sequence[AlignedPair]) -> tuple[list[ScoreRow], list[ScoreRow]]:
    """Validate every pair and return human/judge score rows in CRITERION_ORDER."""
    if not pairs:
        raise CalibrationAlignmentError("calibration needs at least one aligned pair")
    human_rows: list[ScoreRow] = []
    judge_rows: list[ScoreRow] = []
    for annotation, verdict in pairs:
        context = f"trace {annotation.trace_id!r}"
        _require_criteria(list(annotation.scores), context=f"human {context}")
        _require_criteria([j.criterion for j in verdict.judgements], context=f"judge {context}")
        judge_scores = {j.criterion: j.score for j in verdict.judgements}
        human_rows.append([annotation.scores[name] for name in CRITERION_ORDER])
        judge_rows.append([judge_scores[name] for name in CRITERION_ORDER])
    return human_rows, judge_rows


def _qwk_from_rows(
    human_rows: Sequence[Sequence[int]], judge_rows: Sequence[Sequence[int]]
) -> dict[CriterionName, float]:
    """Per-criterion kappa; rows are aligned on CRITERION_ORDER columns."""
    return {
        name: quadratic_weighted_kappa(
            [row[col] for row in human_rows], [row[col] for row in judge_rows]
        )
        for col, name in enumerate(CRITERION_ORDER)
    }


def qwk_by_criterion(pairs: Sequence[AlignedPair]) -> dict[CriterionName, float]:
    """Quadratic weighted kappa for every CriterionName, in CRITERION_ORDER."""
    return _qwk_from_rows(*_score_matrix(pairs))


def human_passes(annotation: HumanAnnotation, *, minimums: Mapping[CriterionName, int]) -> bool:
    """Human pass outcome decided by the judge's own ``passes_thresholds`` rule."""
    _require_criteria(list(annotation.scores), context=f"human {annotation.trace_id!r}")
    judgements = [
        CriterionJudgement(criterion=n, reasoning=HUMAN_REASONING, score=annotation.scores[n])
        for n in CRITERION_ORDER
    ]
    return passes_thresholds(judgements, minimums=minimums)


def evaluate_calibration(
    pairs: Sequence[AlignedPair],
    *,
    rubric_version: str,
    minimums: Mapping[CriterionName, int],
    target_qwk: float = DEFAULT_TARGET_QWK,
) -> CalibrationReport:
    """Build the Stage 4 report; ``meets_target`` compares mean QWK with ``target_qwk``."""
    _require_rubric_version([verdict for _, verdict in pairs], rubric_version)
    human_rows, judge_rows = _score_matrix(pairs)
    by_criterion = _qwk_from_rows(human_rows, judge_rows)
    mean_kappa = sum(by_criterion.values()) / len(CRITERION_ORDER)
    human_flags = [human_passes(annotation, minimums=minimums) for annotation, _ in pairs]
    report = CalibrationReport(
        rubric_version=rubric_version,
        sample_size=len(pairs),
        qwk_by_criterion=by_criterion,
        mean_qwk=mean_kappa,
        spearman_rho=spearman_rho(
            [score for row in human_rows for score in row],
            [score for row in judge_rows for score in row],
        ),
        binary_macro_f1=binary_macro_f1(human_flags, [v.passed for _, v in pairs]),
        meets_target=mean_kappa >= target_qwk,
    )
    logger.info(
        f"Calibration n={len(pairs)} mean_qwk={mean_kappa:.3f} rho={report.spearman_rho:.3f} "
        f"macro_f1={report.binary_macro_f1:.3f} meets_target={report.meets_target}"
    )
    return report


def top_disagreements(
    pairs: Sequence[AlignedPair], *, top_n: int = DEFAULT_TOP_DISAGREEMENTS
) -> list[Disagreement]:
    """Up to ``top_n`` traces with the largest total |human - judge| gap, biggest first."""
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n}")
    human_rows, judge_rows = _score_matrix(pairs)
    ranked: list[Disagreement] = []
    for (annotation, verdict), human_row, judge_row in zip(
        pairs, human_rows, judge_rows, strict=True
    ):
        gap = sum(abs(h - j) for h, j in zip(human_row, judge_row, strict=True))
        if gap > 0:
            ranked.append(Disagreement(annotation.trace_id, gap, annotation, verdict))
    ranked.sort(key=lambda item: (-item.total_gap, item.trace_id))
    return ranked[:top_n]
