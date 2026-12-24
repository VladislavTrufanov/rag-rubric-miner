"""Orchestration: Stage 1 -> Stage 2 -> Stage 3 per batch, then the Stage 5 report."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Final

from rag_rubric_miner.det_checks import run_deterministic_checks
from rag_rubric_miner.judge import RubricDefinition, audit_trace
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.miner import DEFAULT_DISTANCE_THRESHOLD, mine_failure_clusters
from rag_rubric_miner.reporter import build_audit_report
from rag_rubric_miner.schemas import AuditReport, RagTrace, TraceAuditResult

logger = logging.getLogger(__name__)

DEFAULT_FAIL_UNDER_THRESHOLD: Final[float] = 0.8


class PipelineInputError(RuntimeError):
    """The batch or the client wiring violates the pipeline contract."""


def _require_unique_trace_ids(traces: Sequence[RagTrace]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for trace in traces:
        if trace.trace_id in seen:
            duplicates.add(trace.trace_id)
        seen.add(trace.trace_id)
    if duplicates:
        raise PipelineInputError(f"duplicate trace_ids in batch: {sorted(duplicates)}")


def run_pipeline(
    traces: Sequence[RagTrace],
    *,
    rubric: RubricDefinition,
    client: LlmClient | None = None,
    client_factory: Callable[[], LlmClient] | None = None,
    fail_under_threshold: float = DEFAULT_FAIL_UNDER_THRESHOLD,
    require_citations: bool = False,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> AuditReport:
    """Audit ``traces`` end to end and return the gated :class:`AuditReport`.

    Exactly one of ``client`` / ``client_factory`` must be supplied; the factory
    is called at most once so clean or empty batches never touch the network.
    """
    if (client is None) == (client_factory is None):
        raise PipelineInputError("Provide exactly one of client or client_factory.")
    if distance_threshold <= 0.0:
        raise PipelineInputError(f"distance_threshold must be positive, got {distance_threshold}.")
    ordered = list(traces)
    _require_unique_trace_ids(ordered)
    if not ordered:
        logger.info("Empty batch: Stage 1-3 skipped, gate cannot pass")
        return build_audit_report(
            (),
            (),
            rubric_version=rubric.rubric_version,
            fail_under_threshold=fail_under_threshold,
        )

    resolved: list[LlmClient] = []

    def resolve() -> LlmClient:
        """Build the client on first use and reuse it for the rest of the batch."""
        if not resolved:
            if client is not None:
                resolved.append(client)
            elif client_factory is not None:
                resolved.append(client_factory())
            else:
                raise PipelineInputError("Provide exactly one of client or client_factory.")
        return resolved[0]

    results: list[TraceAuditResult] = []
    for trace in ordered:
        det_result = run_deterministic_checks(trace, require_citations=require_citations)
        results.append(
            audit_trace(trace=trace, det_result=det_result, rubric=rubric, client=resolve())
        )
    clusters = mine_failure_clusters(
        results,
        client=resolve(),
        rubric_version=rubric.rubric_version,
        distance_threshold=distance_threshold,
    )
    report = build_audit_report(
        results,
        clusters,
        rubric_version=rubric.rubric_version,
        fail_under_threshold=fail_under_threshold,
    )
    logger.info(
        "Pipeline finished: traces=%d pass_rate=%.4f gate=%s",
        report.total_traces,
        report.pass_rate,
        "PASS" if report.gate_passed else "FAIL",
    )
    return report
