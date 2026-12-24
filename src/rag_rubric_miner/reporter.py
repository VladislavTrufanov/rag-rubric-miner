"""Stage 5: aggregate audit results into an ``AuditReport`` plus JSON/Markdown artifacts."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from rag_rubric_miner.schemas import AuditReport, FailureCluster, TraceAuditResult

logger = logging.getLogger(__name__)

REPORT_JSON_FILENAME: Final[str] = "report.json"
REPORT_MD_FILENAME: Final[str] = "report.md"
VERDICTS_FILENAME: Final[str] = "verdicts.jsonl"
TOP_CLUSTERS_IN_MARKDOWN: Final[int] = 5
MAX_INLINE_CHARS: Final[int] = 160
_TRUNCATION_SUFFIX: Final[str] = "..."
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


class ReportError(RuntimeError):
    """Base class for every Stage 5 failure."""


class ReportWriteError(ReportError):
    """A report artifact could not be written to disk."""


def _validated_threshold(fail_under_threshold: float) -> float:
    """Return the threshold when it is a pass rate in ``[0.0, 1.0]``, else raise."""
    if not 0.0 <= fail_under_threshold <= 1.0:
        raise ValueError(
            f"fail_under_threshold must be within [0.0, 1.0], got {fail_under_threshold}."
        )
    return fail_under_threshold


def build_audit_report(
    results: Sequence[TraceAuditResult],
    clusters: Sequence[FailureCluster] = (),
    *,
    rubric_version: str,
    fail_under_threshold: float,
) -> AuditReport:
    """Count outcomes, apply the quality gate and rank clusters without mutating inputs."""
    threshold = _validated_threshold(fail_under_threshold)
    ordered = list(results)
    total = len(ordered)
    pass_count = sum(1 for result in ordered if result.status == "PASS")
    pass_rate = 0.0 if total == 0 else pass_count / total
    report = AuditReport(
        rubric_version=rubric_version,
        total_traces=total,
        pass_count=pass_count,
        hard_fail_count=sum(1 for result in ordered if result.status == "HARD_FAIL"),
        rubric_fail_count=sum(1 for result in ordered if result.status == "RUBRIC_FAIL"),
        pass_rate=pass_rate,
        fail_under_threshold=threshold,
        gate_passed=total > 0 and pass_rate >= threshold,
        clusters=sorted(clusters, key=lambda cluster: (-cluster.size, cluster.cluster_id)),
        results=ordered,
    )
    logger.info(
        "Built audit report: traces=%d pass_rate=%.4f gate=%s clusters=%d",
        report.total_traces,
        report.pass_rate,
        "PASS" if report.gate_passed else "FAIL",
        len(report.clusters),
    )
    return report


def _inline(text: str, *, escape_pipes: bool = False) -> str:
    """Collapse whitespace, neutralise backticks and truncate to ``MAX_INLINE_CHARS``."""
    collapsed = _WHITESPACE_RE.sub(" ", text.replace("`", "'")).strip()
    limit = MAX_INLINE_CHARS - len(_TRUNCATION_SUFFIX)
    if len(collapsed) > MAX_INLINE_CHARS:
        collapsed = f"{collapsed[:limit].rstrip()}{_TRUNCATION_SUFFIX}"
    return collapsed.replace("|", "\\|") if escape_pipes else collapsed


def _cluster_lines(position: int, cluster: FailureCluster) -> list[str]:
    """Render one numbered cluster section (title, metadata, representative critiques)."""
    lines = [
        f"### {position}. {_inline(cluster.title)} ({cluster.size} failure(s))",
        "",
        f"- **Summary:** {_inline(cluster.summary)}",
        f"- **Recommended fix:** {_inline(cluster.recommended_fix)}",
    ]
    if cluster.sample_trace_ids:
        trace_ids = ", ".join(_inline(trace_id) for trace_id in cluster.sample_trace_ids)
        lines.append(f"- **Sample trace IDs:** {trace_ids}")
    if cluster.representative_critiques:
        lines.append("- **Representative critiques:**")
        lines.extend(f"  - {_inline(critique)}" for critique in cluster.representative_critiques)
    lines.append("")
    return lines


def render_markdown_report(report: AuditReport) -> str:
    """Render the audit report as deterministic Markdown ending with a single newline."""
    gate = "PASS" if report.gate_passed else "FAIL"
    lines: list[str] = [
        "# RAG Rubric Miner Audit Report",
        "",
        f"- **Rubric version:** {_inline(report.rubric_version, escape_pipes=True)}",
        f"- **Gate status:** **{gate}**",
        f"- **Fail-under threshold:** {report.fail_under_threshold:.2%}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total traces | {report.total_traces} |",
        f"| Passed | {report.pass_count} |",
        f"| Hard fails (Stage 1) | {report.hard_fail_count} |",
        f"| Rubric fails (Stage 2) | {report.rubric_fail_count} |",
        f"| Pass rate | {report.pass_rate:.2%} |",
        "",
        f"## Failure clusters ({len(report.clusters)})",
        "",
    ]
    if not report.clusters:
        lines.extend(["_No failure clusters were mined._", ""])
    shown = report.clusters[:TOP_CLUSTERS_IN_MARKDOWN]
    for position, cluster in enumerate(shown, start=1):
        lines.extend(_cluster_lines(position, cluster))
    hidden = len(report.clusters) - len(shown)
    if hidden > 0:
        lines.extend(
            [
                f"_... and {hidden} more cluster(s) not shown (see {REPORT_JSON_FILENAME})._",
                "",
            ]
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def _verdicts_jsonl(report: AuditReport) -> str:
    """Render one ``JudgeVerdict`` per judged trace; hard-failed traces have none."""
    lines: list[str] = []
    for result in report.results:
        verdict = result.judge_verdict
        if verdict is not None:
            lines.append(f"{verdict.model_dump_json()}\n")
    return "".join(lines)


def write_reports(report: AuditReport, out_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json``, ``report.md`` and ``verdicts.jsonl`` under ``out_dir``.

    Returns the JSON and Markdown paths; ``verdicts.jsonl`` is the Stage 4 input.
    """
    json_path = out_dir / REPORT_JSON_FILENAME
    markdown_path = out_dir / REPORT_MD_FILENAME
    verdicts_path = out_dir / VERDICTS_FILENAME
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
        verdicts_path.write_text(_verdicts_jsonl(report), encoding="utf-8")
    except OSError as exc:
        raise ReportWriteError(f"Cannot write reports into {out_dir}: {exc}") from exc
    logger.info("Wrote report artifacts %s, %s and %s", json_path, markdown_path, verdicts_path)
    return json_path, markdown_path
