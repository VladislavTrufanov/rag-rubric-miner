"""Typer entrypoints: ``rubric-miner run`` (audit gate) and ``rubric-miner calibrate``."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Final, TypeVar

import typer
from pydantic import BaseModel, ValidationError

from rag_rubric_miner.cache import SqliteCache
from rag_rubric_miner.calibration import (
    DEFAULT_TARGET_QWK,
    DEFAULT_TOP_DISAGREEMENTS,
    CalibrationError,
    Disagreement,
    align_pairs,
    evaluate_calibration,
    top_disagreements,
)
from rag_rubric_miner.judge import CRITERION_ORDER, RubricDefinition, RubricLoadError, load_rubric
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.miner import DEFAULT_DISTANCE_THRESHOLD
from rag_rubric_miner.pipeline import (
    DEFAULT_FAIL_UNDER_THRESHOLD,
    PipelineInputError,
    run_pipeline,
)
from rag_rubric_miner.reporter import ReportError, write_reports
from rag_rubric_miner.schemas import (
    CriterionName,
    HumanAnnotation,
    JudgeVerdict,
    RagTrace,
    ScoreValue,
)
from rag_rubric_miner.transport import GoogleGenAITransport

logger = logging.getLogger(__name__)

DEFAULT_RUBRIC_PATH: Final[Path] = Path("configs/rubrics/rag_qa_v1.yaml")
DEFAULT_OUT_DIR: Final[Path] = Path("reports/latest")
DEFAULT_CACHE_PATH: Final[Path] = Path(".cache/rag_rubric_miner.sqlite3")
API_KEY_ENV_VARS: Final[tuple[str, ...]] = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
EXIT_INPUT_ERROR: Final[int] = 2

TModel = TypeVar("TModel", bound=BaseModel)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Calibrated RAG evaluation gate: deterministic checks, rubric judge, failure miner.",
)


def default_client_factory() -> LlmClient:
    """Build the production client: cached, rate-limited Google GenAI transport."""
    api_key = next((os.environ[name] for name in API_KEY_ENV_VARS if os.environ.get(name)), None)
    return LlmClient(
        transport=GoogleGenAITransport(api_key=api_key),
        cache=SqliteCache(DEFAULT_CACHE_PATH),
    )


def _fail(message: str) -> typer.BadParameter:
    """Wrap a message as a Typer parameter error (exit code 2)."""
    return typer.BadParameter(message)


def _load_rubric(path: Path) -> RubricDefinition:
    try:
        return load_rubric(path)
    except RubricLoadError as exc:
        raise _fail(str(exc)) from exc


def _load_jsonl(path: Path, model: type[TModel], *, label: str) -> list[TModel]:
    """Parse a JSONL file into ``model`` records, skipping blank lines."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise _fail(f"cannot read {label} file {path}: {exc}") from exc
    records: list[TModel] = []
    for line_number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            records.append(model.model_validate_json(raw))
        except ValidationError as exc:
            raise _fail(f"{label} line {line_number}: {exc}") from exc
    return records


@app.command()
def run(
    traces_file: Annotated[Path, typer.Argument(help="JSONL file with one RagTrace per line.")],
    rubric: Annotated[
        Path, typer.Option("--rubric", help="Versioned rubric YAML.")
    ] = DEFAULT_RUBRIC_PATH,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory for report.json and report.md.")
    ] = DEFAULT_OUT_DIR,
    fail_under: Annotated[
        float,
        typer.Option("--fail-under", min=0.0, max=1.0, help="Minimum pass rate for gate PASS."),
    ] = DEFAULT_FAIL_UNDER_THRESHOLD,
    require_citations: Annotated[
        bool, typer.Option("--require-citations", help="Hard-fail answers that cite no chunk.")
    ] = False,
    distance_threshold: Annotated[
        float,
        typer.Option("--distance-threshold", help="Cosine distance threshold for clustering."),
    ] = DEFAULT_DISTANCE_THRESHOLD,
) -> None:
    """Audit a trace batch, mine failure clusters, write reports and gate on pass rate."""
    definition = _load_rubric(rubric)
    traces = _load_jsonl(traces_file, RagTrace, label="traces")
    try:
        report = run_pipeline(
            traces,
            rubric=definition,
            client_factory=default_client_factory,
            fail_under_threshold=fail_under,
            require_citations=require_citations,
            distance_threshold=distance_threshold,
        )
        json_path, markdown_path = write_reports(report, out_dir)
    except (PipelineInputError, ReportError) as exc:
        typer.echo(f"run failed: {exc}")
        raise typer.Exit(code=EXIT_INPUT_ERROR) from exc
    gate = "PASS" if report.gate_passed else "FAIL"
    typer.echo(
        f"traces={report.total_traces} pass_rate={report.pass_rate:.2%} "
        f"clusters={len(report.clusters)} gate={gate}"
    )
    typer.echo(f"markdown={markdown_path} json={json_path}")
    if not report.gate_passed:
        raise typer.Exit(code=1)


@app.command()
def calibrate(
    verdicts_path: Annotated[
        Path, typer.Option("--verdicts", help="JSONL file of JudgeVerdict records.")
    ],
    annotations_path: Annotated[
        Path, typer.Option("--annotations", help="JSONL file of HumanAnnotation records.")
    ],
    rubric: Annotated[
        Path, typer.Option("--rubric", help="Versioned rubric YAML.")
    ] = DEFAULT_RUBRIC_PATH,
    target_qwk: Annotated[
        float, typer.Option("--target-qwk", min=0.0, max=1.0, help="Mean QWK target.")
    ] = DEFAULT_TARGET_QWK,
    top_n: Annotated[
        int, typer.Option("--top-n", min=0, help="How many disagreements to print.")
    ] = DEFAULT_TOP_DISAGREEMENTS,
) -> None:
    """Compare judge verdicts against human annotations and gate on mean QWK."""
    definition = _load_rubric(rubric)
    verdicts = _load_jsonl(verdicts_path, JudgeVerdict, label="verdicts")
    annotations = _load_jsonl(annotations_path, HumanAnnotation, label="annotations")
    try:
        pairs = align_pairs(annotations, verdicts, rubric_version=definition.rubric_version)
        report = evaluate_calibration(
            pairs,
            rubric_version=definition.rubric_version,
            minimums=definition.pass_criteria.per_criterion_min,
            target_qwk=target_qwk,
        )
        disagreements = top_disagreements(pairs, top_n=top_n)
    except CalibrationError as exc:
        typer.echo(f"calibration error: {exc}")
        raise typer.Exit(code=EXIT_INPUT_ERROR) from exc
    outcome = "PASS" if report.meets_target else "FAIL"
    typer.echo(
        f"rubric_version={report.rubric_version} sample_size={report.sample_size} "
        f"mean_qwk={report.mean_qwk:.3f} target_qwk={target_qwk:.3f} result={outcome}"
    )
    typer.echo(f"spearman_rho={report.spearman_rho:.3f} macro_f1={report.binary_macro_f1:.3f}")
    typer.echo(f"Top disagreements ({len(disagreements)}):")
    for disagreement in disagreements:
        typer.echo(_disagreement_line(disagreement))
    if not report.meets_target:
        raise typer.Exit(code=1)


def _score_row(scores: Mapping[CriterionName, ScoreValue]) -> str:
    """Render a score row in ``CRITERION_ORDER`` as ``1/2/3``."""
    return "/".join(str(scores[name]) for name in CRITERION_ORDER)


def _disagreement_line(disagreement: Disagreement) -> str:
    """Format one disagreement as ``  - <trace>: gap=.. human=1/2/3 judge=1/2/3``."""
    human = _score_row(disagreement.annotation.scores)
    judge_by_name = {item.criterion: item.score for item in disagreement.verdict.judgements}
    judge = _score_row({name: judge_by_name[name] for name in CRITERION_ORDER})
    return f"  - {disagreement.trace_id}: gap={disagreement.total_gap} human={human} judge={judge}"


if __name__ == "__main__":
    app()
