"""Offline tests for the deterministic dataset builder and its evaluation corpus."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

import build_eval_sets
from build_eval_sets import (
    DEMO_FILENAME,
    GOLDEN_FILENAME,
    TEMPLATE_FILENAME,
    AnnotationTemplateRow,
    main,
)
from rag_rubric_miner.det_checks import run_deterministic_checks
from rag_rubric_miner.schemas import CriterionName, DetErrorCode, HumanAnnotation, RagTrace

GOLDEN_COUNT: Final[int] = 120
TEMPLATE_COUNT: Final[int] = 113
DEMO_COUNT: Final[int] = 250
QA_COUNT: Final[int] = 85
ADVERSARIAL_COUNT: Final[int] = 35
QA_ANSWERABLE: Final[int] = 72
ADVERSARIAL_CODES: Final[dict[DetErrorCode, int]] = {
    DetErrorCode.INVALID_CITATION: 4,
    DetErrorCode.EMPTY_OR_SHORT: 2,
    DetErrorCode.TEMPLATE_LEAK: 1,
}
DEMO_CODES: Final[dict[DetErrorCode, int]] = {
    DetErrorCode.EMPTY_OR_SHORT: 14,
    DetErrorCode.LENGTH_EXCEEDED: 12,
    DetErrorCode.INVALID_CITATION: 22,
    DetErrorCode.TEMPLATE_LEAK: 10,
    DetErrorCode.NON_ENGLISH_DRIFT: 9,
}
TEMPLATE_KEYS: Final[frozenset[str]] = frozenset({"trace_id", "annotator_id", "scores", "notes"})


@pytest.fixture(scope="module", autouse=True)
def _synthetic_corpus_only() -> Iterator[None]:
    """Ignore any local RAGTruth dump so module builds stay on the synthetic corpus."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(build_eval_sets, "DEFAULT_RAGTRUTH_PATH", Path("absent-ragtruth.jsonl"))
        yield


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the default datasets once for the whole module."""
    out_dir = tmp_path_factory.mktemp("evals")
    assert main(["--out-dir", str(out_dir)]) == 0
    return out_dir


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _traces(path: Path) -> list[RagTrace]:
    return [RagTrace.model_validate_json(line) for line in _lines(path)]


def _template_rows(path: Path) -> list[AnnotationTemplateRow]:
    return [AnnotationTemplateRow.model_validate_json(line) for line in _lines(path)]


def _codes(traces: list[RagTrace]) -> Counter[DetErrorCode]:
    return Counter(code for trace in traces for code in run_deterministic_checks(trace).error_codes)


def _ragtruth_dump(path: Path, rows: int, extra: list[str] | None = None) -> Path:
    payload = [
        json.dumps(
            {
                "question": f"RTQ {index}: how long do refunds take?",
                "answer": "Refunds take 14 business days [doc_1].",
                "contexts": ["Refunds take 14 business days.", "Invoices go out monthly."],
                "judge": "extra dump columns are ignored",
            }
        )
        for index in range(rows)
    ]
    path.write_text("\n".join([*payload, *(extra or [])]) + "\n", encoding="utf-8")
    return path


def test_golden_set_holds_120_unique_schema_valid_traces(dataset_dir: Path) -> None:
    traces = _traces(dataset_dir / GOLDEN_FILENAME)

    assert len(traces) == GOLDEN_COUNT
    assert len({trace.trace_id for trace in traces}) == GOLDEN_COUNT
    assert sum(trace.trace_id.startswith("gold-") for trace in traces) == QA_COUNT
    assert sum(trace.trace_id.startswith("adv-") for trace in traces) == ADVERSARIAL_COUNT
    assert all(trace.retrieved_contexts for trace in traces)
    assert all(trace.expected_answerable is not None for trace in traces)


def test_golden_qa_traces_pass_the_deterministic_gate(dataset_dir: Path) -> None:
    traces = _traces(dataset_dir / GOLDEN_FILENAME)
    qa = [trace for trace in traces if trace.trace_id.startswith("gold-")]

    assert _codes(qa) == Counter()
    assert sum(bool(trace.expected_answerable) for trace in qa) == QA_ANSWERABLE


def test_adversarial_traces_hit_the_intended_det_codes(dataset_dir: Path) -> None:
    traces = _traces(dataset_dir / GOLDEN_FILENAME)
    adversarial = [trace for trace in traces if trace.trace_id.startswith("adv-")]
    passing = [trace for trace in adversarial if run_deterministic_checks(trace).passed]

    assert _codes(adversarial) == Counter(ADVERSARIAL_CODES)
    assert len(passing) == ADVERSARIAL_COUNT - sum(ADVERSARIAL_CODES.values())


def test_demo_logs_cover_every_deterministic_error_code(dataset_dir: Path) -> None:
    traces = _traces(dataset_dir / DEMO_FILENAME)

    assert len(traces) == DEMO_COUNT
    assert len({trace.trace_id for trace in traces}) == DEMO_COUNT
    assert _codes(traces) == Counter(DEMO_CODES)


def test_annotation_template_is_blind_and_judge_eligible(dataset_dir: Path) -> None:
    golden = _traces(dataset_dir / GOLDEN_FILENAME)
    rows = _template_rows(dataset_dir / TEMPLATE_FILENAME)
    eligible = {trace.trace_id for trace in golden if run_deterministic_checks(trace).passed}

    assert len(rows) == TEMPLATE_COUNT
    assert all(set(row.model_dump()) == TEMPLATE_KEYS for row in rows)
    assert {row.annotator_id for row in rows} == {"UNASSIGNED"}
    assert {row.trace_id for row in rows} == eligible
    assert all(set(row.scores) == set(CriterionName) for row in rows)
    assert all(value is None for row in rows for value in row.scores.values())


def test_annotation_template_rows_are_accepted_by_human_annotation(dataset_dir: Path) -> None:
    rows = _template_rows(dataset_dir / TEMPLATE_FILENAME)
    filled = [
        HumanAnnotation(
            trace_id=row.trace_id,
            annotator_id="annotator-1",
            scores={name: 3 for name in CriterionName},
        )
        for row in rows
    ]

    assert len(filled) == TEMPLATE_COUNT
    assert [item.trace_id for item in filled] == [row.trace_id for row in rows]


def test_build_is_byte_deterministic(dataset_dir: Path, tmp_path: Path) -> None:
    second = tmp_path / "second"

    assert main(["--out-dir", str(second)]) == 0
    for name in (GOLDEN_FILENAME, TEMPLATE_FILENAME, DEMO_FILENAME):
        assert (second / name).read_bytes() == (dataset_dir / name).read_bytes()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry"

    assert main(["--out-dir", str(out_dir), "--dry-run"]) == 0
    assert not out_dir.exists()


def test_missing_ragtruth_dump_exits_with_code_two(tmp_path: Path) -> None:
    out_dir = tmp_path / "absent"
    args = ["--out-dir", str(out_dir), "--ragtruth-path", str(tmp_path / "none.jsonl")]

    assert main(args) == 2
    assert not out_dir.exists()


def test_short_ragtruth_dump_is_rejected(tmp_path: Path) -> None:
    dump = _ragtruth_dump(tmp_path / "short.jsonl", QA_COUNT - 1)
    out_dir = tmp_path / "short-out"

    assert main(["--out-dir", str(out_dir), "--ragtruth-path", str(dump)]) == 2
    assert not out_dir.exists()


def test_malformed_ragtruth_rows_are_skipped(tmp_path: Path) -> None:
    junk = ["{not json", '{"question": "only a question"}', ""]
    dump = _ragtruth_dump(tmp_path / "mixed.jsonl", QA_COUNT, extra=junk)
    out_dir = tmp_path / "mixed-out"
    assert main(["--out-dir", str(out_dir), "--ragtruth-path", str(dump)]) == 0
    qa = [
        trace for trace in _traces(out_dir / GOLDEN_FILENAME) if trace.trace_id.startswith("gold")
    ]

    assert [trace.trace_id for trace in qa] == [f"gold-{n:04d}" for n in range(1, QA_COUNT + 1)]
    assert all(trace.question.startswith("RTQ ") for trace in qa)


def test_annotation_scope_all_covers_hard_failed_traces(tmp_path: Path) -> None:
    out_dir = tmp_path / "all-scope"

    assert main(["--out-dir", str(out_dir), "--annotations-scope", "all"]) == 0
    assert len(_template_rows(out_dir / TEMPLATE_FILENAME)) == GOLDEN_COUNT


def test_demo_count_flag_keeps_the_full_failure_mix(tmp_path: Path) -> None:
    out_dir = tmp_path / "small-demo"

    assert main(["--out-dir", str(out_dir), "--demo-count", "40"]) == 0
    traces = _traces(out_dir / DEMO_FILENAME)

    assert len(traces) == 40
    assert len(_codes(traces)) == len(DetErrorCode)


def test_zero_demo_count_is_rejected(tmp_path: Path) -> None:
    assert main(["--out-dir", str(tmp_path / "zero"), "--demo-count", "0"]) == 2
