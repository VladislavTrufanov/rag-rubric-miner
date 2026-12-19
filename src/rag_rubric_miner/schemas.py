from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ScoreValue = Literal[1, 2, 3]


class StrictModel(BaseModel):
    """Base contract for all cross-module data structures."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# --- Stage 0: Input Data Contract ---


class ContextChunk(StrictModel):
    doc_id: str = Field(min_length=1)
    text: str


class RagTrace(StrictModel):
    trace_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    retrieved_contexts: list[ContextChunk]
    model_answer: str
    expected_answerable: bool | None = None


# --- Stage 1: Deterministic Gate ---


class DetErrorCode(StrEnum):
    EMPTY_OR_SHORT = "EMPTY_OR_SHORT"
    LENGTH_EXCEEDED = "LENGTH_EXCEEDED"
    INVALID_CITATION = "INVALID_CITATION"
    TEMPLATE_LEAK = "TEMPLATE_LEAK"
    NON_ENGLISH_DRIFT = "NON_ENGLISH_DRIFT"


class DeterministicCheckResult(StrictModel):
    trace_id: str
    passed: bool
    error_codes: list[DetErrorCode] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


# --- Stage 2: Calibrated Rubric LLM-as-a-Judge ---


class CriterionName(StrEnum):
    FAITHFULNESS = "faithfulness"
    COMPLETENESS = "completeness"
    ABSTENTION = "abstention"


class CriterionJudgement(StrictModel):
    criterion: CriterionName
    reasoning: str = Field(
        min_length=10,
        description="Evidence-based explanation grounded in retrieved_contexts BEFORE scoring.",
    )
    score: ScoreValue = Field(
        description="Discrete rubric score: 1 = Fail, 2 = Partial, 3 = Pass.",
    )


class JudgeResponsePayload(StrictModel):
    """Schema enforced on structured output from Gemma 4 31B."""

    judgements: list[CriterionJudgement] = Field(min_length=1)


class JudgeVerdict(StrictModel):
    trace_id: str
    rubric_version: str
    judgements: list[CriterionJudgement]
    passed: bool
    from_cache: bool = False


# --- Stage 3: Failure-Mode Mining ---


class FailureSource(StrEnum):
    DETERMINISTIC = "deterministic"
    JUDGE = "judge"


class FailureItem(StrictModel):
    trace_id: str
    source: FailureSource
    failure_tag: str
    critique_text: str = Field(
        min_length=5,
        description="Explanation of why the trace failed; used as input for embedding clustering.",
    )


class FailureCluster(StrictModel):
    cluster_id: int
    title: str
    summary: str
    recommended_fix: str
    size: int = Field(ge=1)
    sample_trace_ids: list[str]
    representative_critiques: list[str]


# --- Stage 4: Calibration & Reporting ---


class HumanAnnotation(StrictModel):
    trace_id: str
    annotator_id: str
    scores: dict[CriterionName, ScoreValue]
    notes: str | None = None


class CalibrationReport(StrictModel):
    rubric_version: str
    sample_size: int = Field(ge=1)
    qwk_by_criterion: dict[CriterionName, float]
    mean_qwk: float
    spearman_rho: float
    binary_macro_f1: float
    meets_target: bool


class TraceAuditResult(StrictModel):
    trace_id: str
    status: Literal["PASS", "HARD_FAIL", "RUBRIC_FAIL"]
    det_result: DeterministicCheckResult
    judge_verdict: JudgeVerdict | None = None


class AuditReport(StrictModel):
    rubric_version: str
    total_traces: int = Field(ge=0)
    pass_count: int = Field(ge=0)
    hard_fail_count: int = Field(ge=0)
    rubric_fail_count: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    fail_under_threshold: float = Field(ge=0.0, le=1.0)
    gate_passed: bool
    clusters: list[FailureCluster]
    results: list[TraceAuditResult]
