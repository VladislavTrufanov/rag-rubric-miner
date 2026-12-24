"""Stage 2: calibrated LLM-as-a-Judge driven by a versioned YAML rubric.

Rubric YAML -> validated models -> rendered prompt -> cached ``LlmClient`` call
-> thresholded ``JudgeVerdict``; Stage 1 hard failures never reach the model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Formatter
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.schemas import (
    ContextChunk,
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    JudgeResponsePayload,
    JudgeVerdict,
    RagTrace,
    ScoreValue,
    TraceAuditResult,
)

logger = logging.getLogger(__name__)

CRITERION_ORDER: Final[tuple[CriterionName, ...]] = tuple(CriterionName)
EMPTY_CONTEXT_PLACEHOLDER: Final[str] = "(no retrieved contexts were provided)"
_ANCHOR_SCORES: Final[frozenset[int]] = frozenset({1, 2, 3})
_ALL_CRITERIA: Final[frozenset[CriterionName]] = frozenset(CriterionName)


class JudgeError(RuntimeError):
    """Base class for every Stage 2 failure."""


class RubricLoadError(JudgeError):
    """The rubric YAML is unreadable, malformed, or violates the contract."""


class IncompleteJudgeResponseError(JudgeError):
    """The judge returned something other than exactly the three criteria."""


class TraceAlignmentError(JudgeError):
    """A deterministic result and its trace disagree on ``trace_id``."""


class _FrozenContract(BaseModel):
    """Strict base for consumed rubric sections: no unknown or missing keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class JudgeSettings(_FrozenContract):
    """Model, determinism and cache settings for the judge call."""

    model: str = Field(min_length=1)
    temperature: float
    max_output_tokens: int = Field(gt=0)
    response_format: str = Field(min_length=1)
    cache_namespace: str = Field(min_length=1)

    @field_validator("temperature")
    @classmethod
    def _temperature_is_deterministic(cls, value: float) -> float:
        if value != 0.0:
            raise ValueError(f"judge.temperature must stay 0.0 for calibration, got {value}.")
        return value


class PassCriteria(_FrozenContract):
    """Pass formula plus the per-criterion minimum scores it encodes."""

    formula: str = Field(min_length=1)
    per_criterion_min: dict[CriterionName, ScoreValue]
    notes: list[str] = Field(default_factory=list)


class CriterionSpec(_FrozenContract):
    """One rubric criterion: description, evidence rules and 1/2/3 anchors."""

    name: CriterionName
    description: str = Field(min_length=1)
    evidence_rules: list[str] = Field(min_length=1)
    anchors: dict[int, str]


class RubricDefinition(BaseModel):
    """Validated rubric for Stage 2; non-judge YAML sections stay untouched."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    rubric_version: str = Field(min_length=1)
    rubric_language: str = "en"
    judge: JudgeSettings
    criteria: list[CriterionSpec] = Field(min_length=3, max_length=3)
    pass_criteria: PassCriteria
    system_instruction: str = Field(min_length=1)
    prompt_template: str = Field(min_length=1)
    prompt_variables: list[str] = Field(default_factory=list)
    forbidden_prompt_fields: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _matches_contract(self) -> RubricDefinition:
        if tuple(spec.name for spec in self.criteria) != CRITERION_ORDER:
            raise ValueError(f"criteria must be exactly {CRITERION_ORDER} in that order.")
        if set(self.pass_criteria.per_criterion_min) != _ALL_CRITERIA:
            raise ValueError("per_criterion_min must define every CriterionName exactly once.")
        for spec in self.criteria:
            if set(spec.anchors) != _ANCHOR_SCORES or not all(
                text.strip() for text in spec.anchors.values()
            ):
                raise ValueError(f"{spec.name} anchors must define non-empty 1/2/3 texts.")
        if _template_placeholders(self.prompt_template) != frozenset(self.prompt_variables):
            raise ValueError("prompt_template placeholders must equal prompt_variables.")
        prompt_text = f"{self.system_instruction}\n{self.prompt_template}"
        for forbidden in self.forbidden_prompt_fields:
            if forbidden in prompt_text:
                raise ValueError(f"{forbidden!r} must never appear in the judge prompt.")
        return self


def _template_placeholders(template: str) -> frozenset[str]:
    """Return the ``str.format`` field names referenced by ``template``."""
    return frozenset(field for _, field, _, _ in Formatter().parse(template) if field)


def load_rubric(path: Path) -> RubricDefinition:
    """Load and validate a rubric YAML file; any problem raises RubricLoadError."""
    try:
        payload: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        rubric = RubricDefinition.model_validate(payload)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise RubricLoadError(f"Cannot load rubric from {path}: {exc}") from exc
    logger.info("Loaded rubric %s (version=%s)", path, rubric.rubric_version)
    return rubric


def render_contexts(chunks: Sequence[ContextChunk]) -> str:
    """Render chunks as ``[doc_id] text`` blocks, or an explicit empty placeholder."""
    if not chunks:
        return EMPTY_CONTEXT_PLACEHOLDER
    return "\n\n".join(f"[{chunk.doc_id}] {chunk.text.strip()}" for chunk in chunks)


def render_prompt(*, rubric: RubricDefinition, trace: RagTrace) -> str:
    """Merge ``system_instruction`` with the rendered ``prompt_template``."""
    body = rubric.prompt_template.format(
        question=trace.question,
        retrieved_contexts=render_contexts(trace.retrieved_contexts),
        model_answer=trace.model_answer,
    )
    return f"{rubric.system_instruction.strip()}\n\n{body.strip()}"


def passes_thresholds(
    judgements: Sequence[CriterionJudgement], *, minimums: Mapping[CriterionName, int]
) -> bool:
    """Return True when every criterion reaches its ``per_criterion_min`` score."""
    return all(judgement.score >= minimums[judgement.criterion] for judgement in judgements)


def _canonical_judgements(payload: JudgeResponsePayload) -> list[CriterionJudgement]:
    """Order judgements by ``CRITERION_ORDER``, rejecting missing or duplicate criteria."""
    by_name = {judgement.criterion: judgement for judgement in payload.judgements}
    if len(payload.judgements) != len(CRITERION_ORDER) or set(by_name) != _ALL_CRITERIA:
        missing = [name.value for name in CRITERION_ORDER if name not in by_name]
        raise IncompleteJudgeResponseError(
            f"Judge must score exactly {[n.value for n in CRITERION_ORDER]}; missing {missing}"
        )
    return [by_name[name] for name in CRITERION_ORDER]


def judge_trace(*, trace: RagTrace, rubric: RubricDefinition, client: LlmClient) -> JudgeVerdict:
    """Score one Stage-1-clean trace, applying thresholds only after validation."""
    prompt = render_prompt(rubric=rubric, trace=trace)
    cached = client.judge(prompt=prompt, rubric_version=rubric.rubric_version)
    judgements = _canonical_judgements(cached.value)
    passed = passes_thresholds(judgements, minimums=rubric.pass_criteria.per_criterion_min)
    return JudgeVerdict(
        trace_id=trace.trace_id,
        rubric_version=rubric.rubric_version,
        judgements=judgements,
        passed=passed,
        from_cache=cached.from_cache,
    )


def audit_trace(
    *,
    trace: RagTrace,
    det_result: DeterministicCheckResult,
    rubric: RubricDefinition,
    client: LlmClient,
) -> TraceAuditResult:
    """Run Stage 1 + Stage 2 for one trace; hard failures never reach the LLM."""
    if det_result.trace_id != trace.trace_id:
        raise TraceAlignmentError(
            f"det_result.trace_id={det_result.trace_id!r} != trace.trace_id={trace.trace_id!r}"
        )
    if not det_result.passed:
        logger.info("Trace %s hard-failed Stage 1; judge skipped", trace.trace_id)
        return TraceAuditResult(
            trace_id=trace.trace_id, status="HARD_FAIL", det_result=det_result, judge_verdict=None
        )
    verdict = judge_trace(trace=trace, rubric=rubric, client=client)
    status: Literal["PASS", "RUBRIC_FAIL"] = "PASS" if verdict.passed else "RUBRIC_FAIL"
    return TraceAuditResult(
        trace_id=trace.trace_id, status=status, det_result=det_result, judge_verdict=verdict
    )
