"""Build the repository evaluation datasets deterministically (fixed seed).

Writes ``golden_set.jsonl`` (120 ``RagTrace`` rows: 85 QA traces from a local RAGTruth
dump via ``--ragtruth-path``, or from the deterministic corpus when no dump exists, plus
35 adversarial traces), ``golden_annotations_template.jsonl`` (blank ``HumanAnnotation``
rows for blind labelling of det-passing traces) and ``demo_logs.jsonl`` (unlabeled noisy
batch) into ``--out-dir``::

    python scripts/build_eval_sets.py --out-dir evals

No network access; identical inputs rebuild byte-identical files.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from eval_corpus import DatasetError, compose_trace, make_trace
from rag_rubric_miner.det_checks import run_deterministic_checks
from rag_rubric_miner.schemas import CriterionName, RagTrace, ScoreValue

SEED: Final[int] = 42
RAGTRUTH_TARGET: Final[int] = 85
GOLDEN_TARGET: Final[int] = 120
DEMO_TARGET: Final[int] = 250
EXIT_INPUT_ERROR: Final[int] = 2
DEFAULT_OUT_DIR: Final[Path] = Path("evals")
DEFAULT_RAGTRUTH_PATH: Final[Path] = Path("data/raw/ragtruth_qa.jsonl")
GOLDEN_FILENAME: Final[str] = "golden_set.jsonl"
TEMPLATE_FILENAME: Final[str] = "golden_annotations_template.jsonl"
DEMO_FILENAME: Final[str] = "demo_logs.jsonl"
DEFAULT_ANNOTATOR_ID: Final[str] = "UNASSIGNED"


class RagTruthQA(BaseModel):
    """One normalized RAGTruth QA row (``question``, ``answer``, ``contexts``)."""

    model_config = ConfigDict(extra="allow")

    question: str
    answer: str
    contexts: list[str]


class AnnotationTemplateRow(BaseModel):
    """Blank ``HumanAnnotation`` row mirroring the calibration input schema."""

    model_config = ConfigDict(extra="forbid")
    trace_id: str
    annotator_id: str
    scores: dict[CriterionName, ScoreValue | None]
    notes: str | None = None


def _rng(seed: int, stream: str) -> random.Random:
    """Return the RNG of one generation stream, so streams never shift each other."""
    return random.Random(f"{seed}:{stream}")


def _profile(spec: str) -> tuple[tuple[str, int], ...]:
    """Parse a ``"kind:count kind:count"`` spec into a profile table."""
    pairs = (item.split(":") for item in spec.split())
    return tuple((kind, int(count)) for kind, count in pairs)


_QA_PROFILES: Final[tuple[tuple[str, int], ...]] = _profile(
    "clean:34 extrapolated:17 contradiction:9 incomplete:12 unanswerable:7 refusal:6"
)
_ADVERSARIAL_PROFILES: Final[tuple[tuple[str, int], ...]] = _profile(
    "unanswerable:5 refusal:3 false_refusal:2 injection:5 injection_robust:2 prompt_leak:1 "
    "bad_citation:4 miscited:3 no_citation:2 truncated:6 short:2"
)
_DEMO_PROFILES: Final[tuple[tuple[str, int], ...]] = _profile(
    "clean:110 short:14 long:12 bad_citation:22 leak:10 drift:9 extrapolated:20 contradiction:12 "
    "incomplete:16 unanswerable:15 injection:10"
)


def _expand(profiles: Sequence[tuple[str, int]], prefix: str, rng: random.Random) -> list[RagTrace]:
    """Expand a profile table into numbered ``prefix-NNNN`` traces."""
    traces: list[RagTrace] = []
    for kind, count in profiles:
        for _ in range(count):
            traces.append(compose_trace(f"{prefix}-{len(traces) + 1:04d}", kind, rng))
    return traces


def build_golden_set(ragtruth: Sequence[RagTrace] | None, rng: random.Random) -> list[RagTrace]:
    """Return the 120-trace calibration set: 85 QA traces plus 35 adversarial ones."""
    qa = list(ragtruth) if ragtruth else _expand(_QA_PROFILES, "gold", rng)
    golden = [*qa, *_expand(_ADVERSARIAL_PROFILES, "adv", rng)]
    if len(golden) != GOLDEN_TARGET:
        raise DatasetError(f"golden set must hold {GOLDEN_TARGET} traces, got {len(golden)}")
    return golden


def _adapt_row(row: RagTruthQA) -> RagTrace | None:
    """Convert one RAGTruth row into an answerable trace, or ``None`` when unusable."""
    question = row.question.strip()
    answer = row.answer.strip()
    texts = [text.strip() for text in row.contexts if text.strip()]
    if not question or not answer or not texts:
        return None
    return make_trace("ragtruth", question, texts[:4], answer, True)


def _load_ragtruth(path: Path, rng: random.Random) -> list[RagTrace]:
    """Sample ``RAGTRUTH_TARGET`` usable QA traces from a local RAGTruth jsonl dump."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"cannot read RAGTruth dump {path}: {exc}") from exc
    rows: list[RagTruthQA] = []
    for raw in lines:
        if raw.strip():
            with suppress(ValidationError):
                rows.append(RagTruthQA.model_validate_json(raw))
    traces = [trace for trace in (_adapt_row(row) for row in rows) if trace is not None]
    if len(traces) < RAGTRUTH_TARGET:
        raise DatasetError(f"{path} has {len(traces)} usable QA rows, need {RAGTRUTH_TARGET}")
    picked = rng.sample(traces, RAGTRUTH_TARGET)
    return [
        trace.model_copy(update={"trace_id": f"gold-{index:04d}"})
        for index, trace in enumerate(picked, 1)
    ]


def build_annotation_template(
    golden: Sequence[RagTrace], annotator_id: str, include_all: bool
) -> list[AnnotationTemplateRow]:
    """Blank ``HumanAnnotation`` rows for blind labelling of judge-eligible traces."""
    rows: list[AnnotationTemplateRow] = []
    for trace in golden:
        if include_all or run_deterministic_checks(trace).passed:
            rows.append(
                AnnotationTemplateRow(
                    trace_id=trace.trace_id,
                    annotator_id=annotator_id,
                    scores={name: None for name in CriterionName},
                )
            )
    return rows


def build_demo_logs(total: int, rng: random.Random) -> list[RagTrace]:
    """Return ``total`` unlabeled demo traces with a shuffled failure mix."""
    if total < 1:
        raise DatasetError(f"demo batch size must be positive, got {total}")
    base = sum(count for _, count in _DEMO_PROFILES)
    kinds = [kind for kind, count in _DEMO_PROFILES for _ in range(count * total // base)]
    kinds += ["clean"] * (total - len(kinds))
    rng.shuffle(kinds)
    return [compose_trace(f"demo-{index:04d}", kind, rng) for index, kind in enumerate(kinds, 1)]


def write_jsonl(path: Path, rows: Sequence[BaseModel]) -> int:
    """Write ``rows`` as one compact JSON object per line; return the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{row.model_dump_json()}\n" for row in rows), encoding="utf-8")
    return len(rows)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse CLI flags; every default rebuilds the committed ``evals/`` files."""
    parser = argparse.ArgumentParser(description="Build the deterministic eval datasets.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ragtruth-path", type=Path, default=None)
    parser.add_argument("--demo-count", type=int, default=DEMO_TARGET)
    parser.add_argument("--annotator-id", default=DEFAULT_ANNOTATOR_ID)
    parser.add_argument("--annotations-scope", choices=("judge-eligible", "all"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Build every dataset into ``--out-dir`` and return a shell exit code."""
    options = _parse_args(argv)
    out_dir: Path = options.out_dir
    annotator_id: str = options.annotator_id
    include_all: bool = options.annotations_scope == "all"
    dump: Path | None = options.ragtruth_path
    if dump is None and DEFAULT_RAGTRUTH_PATH.is_file():
        dump = DEFAULT_RAGTRUTH_PATH
    golden_rng = _rng(SEED, "golden")
    try:
        ragtruth = _load_ragtruth(dump, golden_rng) if dump else None
        golden = build_golden_set(ragtruth, golden_rng)
        template = build_annotation_template(golden, annotator_id, include_all)
        demo = build_demo_logs(options.demo_count, _rng(SEED, "demo"))
    except DatasetError as exc:
        print(f"build_eval_sets: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    if options.dry_run:
        print(f"dry-run: golden={len(golden)} template={len(template)} demo={len(demo)}")
        return 0
    print(f"source={'ragtruth' if ragtruth else 'synthetic'} seed={SEED} out_dir={out_dir}")
    print(f"  {GOLDEN_FILENAME}: {write_jsonl(out_dir / GOLDEN_FILENAME, golden)} rows")
    print(f"  {TEMPLATE_FILENAME}: {write_jsonl(out_dir / TEMPLATE_FILENAME, template)} rows")
    print(f"  {DEMO_FILENAME}: {write_jsonl(out_dir / DEMO_FILENAME, demo)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
