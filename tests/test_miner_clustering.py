"""Offline tests for Stage 3 clustering (``cluster_vectors``) and cluster synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

import pytest

from rag_rubric_miner import miner
from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.miner import (
    DEFAULT_DISTANCE_THRESHOLD,
    MAX_REPRESENTATIVE_CRITIQUES,
    MAX_SAMPLE_TRACE_IDS,
    UNSPECIFIED_DET_TAG,
    cluster_vectors,
    mine_failure_clusters,
)
from rag_rubric_miner.schemas import (
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    DetErrorCode,
    JudgeVerdict,
    ScoreValue,
    TraceAuditResult,
)

RUBRIC_VERSION: Final[str] = "rag_qa_v1"
REASONING: Final[str] = "The answer leaves a claim unsupported by the retrieved chunk."
Scores = Mapping[CriterionName, ScoreValue]


class ScriptedTransport(Protocol):
    """Typed view of ``conftest.FakeTransport`` without importing conftest here."""

    embed_outputs: list[list[float] | Exception]


def _deterministic_result(trace_id: str, reason: str) -> TraceAuditResult:
    det = DeterministicCheckResult(
        trace_id=trace_id,
        passed=False,
        error_codes=[DetErrorCode.EMPTY_OR_SHORT],
        reasons=[reason],
    )
    return TraceAuditResult(trace_id=trace_id, status="HARD_FAIL", det_result=det)


def _judge_result(trace_id: str, scores: Scores) -> TraceAuditResult:
    det = DeterministicCheckResult(trace_id=trace_id, passed=True)
    verdict = JudgeVerdict(
        trace_id=trace_id,
        rubric_version=RUBRIC_VERSION,
        judgements=[
            CriterionJudgement(criterion=name, reasoning=REASONING, score=scores[name])
            for name in CriterionName
            if name in scores
        ],
        passed=False,
    )
    return TraceAuditResult(trace_id=trace_id, status="PASS", det_result=det, judge_verdict=verdict)


@pytest.fixture
def forbid_sklearn(monkeypatch: pytest.MonkeyPatch) -> None:
    def _bomb(*args: object, **kwargs: object) -> object:
        raise AssertionError("AgglomerativeClustering must not be called for this input.")

    monkeypatch.setattr(miner, "AgglomerativeClustering", _bomb)


@pytest.mark.parametrize(
    ("vectors", "expected"),
    [
        ([], []),
        ([[1.0, 0.0]], [[0]]),
        ([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], [[0, 1, 2]]),
        ([[0.0, 0.0], [0.0, 0.0]], [[0, 1]]),
    ],
    ids=["zero-items", "one-item", "identical", "all-zero"],
)
def test_cluster_vectors_short_circuits_without_sklearn(
    vectors: Sequence[Sequence[float]], expected: list[list[int]], forbid_sklearn: None
) -> None:
    assert cluster_vectors(vectors) == expected


@pytest.mark.parametrize(
    ("vectors", "threshold", "expected"),
    [
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.05, [[0], [1], [2]]),
        ([[1.0, 0.0, 0.0], [0.999, 0.001, 0.0], [0.0, 1.0, 0.0]], 0.35, [[0, 1], [2]]),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 1.5, [[0, 1]]),
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 0.35, [[0], [1], [2]]),
    ],
    ids=["orthogonal", "close-plus-orthogonal", "high-threshold", "zero-isolated"],
)
def test_cluster_vectors_geometry_table(
    vectors: Sequence[Sequence[float]], threshold: float, expected: list[list[int]]
) -> None:
    assert cluster_vectors(vectors, distance_threshold=threshold) == expected


@pytest.mark.parametrize(
    ("vectors", "threshold", "message"),
    [
        ([[1.0, 0.0]], 0.0, "distance_threshold"),
        ([[1.0, 0.0], [0.0, 1.0]], -0.5, "distance_threshold"),
        ([[1.0, 0.0], [0.0, 1.0, 0.0]], DEFAULT_DISTANCE_THRESHOLD, "dimension"),
    ],
    ids=["zero-threshold", "negative-threshold", "ragged-dimensions"],
)
def test_cluster_vectors_rejects_invalid_inputs(
    vectors: Sequence[Sequence[float]], threshold: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cluster_vectors(vectors, distance_threshold=threshold)


def test_mine_single_failure_renders_profile_copy(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    result = _deterministic_result("trace-1", "Answer number one is empty.")
    fake_transport.embed_outputs.append([1.0, 0.0])

    clusters = mine_failure_clusters([result], client=llm_client, rubric_version=RUBRIC_VERSION)

    assert len(clusters) == 1
    cluster = clusters[0]
    assert (cluster.cluster_id, cluster.size) == (0, 1)
    assert cluster.title == "Empty or short answers"
    assert cluster.recommended_fix == "Reject empty output."
    assert cluster.summary == "1 failure(s) dominated by 'EMPTY_OR_SHORT'. Blank or too brief."
    assert cluster.representative_critiques == ["[EMPTY_OR_SHORT] Answer number one is empty."]
    assert cluster.sample_trace_ids == ["trace-1"]


def test_mine_sorts_clusters_by_size_descending(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    results = [_deterministic_result(f"trace-{i}", f"Answer {i} is empty.") for i in range(1, 7)]
    fake_transport.embed_outputs.extend(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.05, 0.0],
            [0.98, 0.0, 0.05],
            [0.0, 1.0, 0.0],
            [0.02, 0.99, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    clusters = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    assert [cluster.size for cluster in clusters] == [3, 2, 1]
    assert [cluster.cluster_id for cluster in clusters] == [0, 1, 2]
    assert sorted(clusters[0].sample_trace_ids) == ["trace-1", "trace-2", "trace-3"]
    assert sorted(clusters[1].sample_trace_ids) == ["trace-4", "trace-5"]
    assert clusters[2].sample_trace_ids == ["trace-6"]
    assert {cluster.title for cluster in clusters} == {"Empty or short answers"}


def test_mine_dominant_tag_breaks_ties_alphabetically(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    results = [
        _judge_result("trace-1", {CriterionName.FAITHFULNESS: 2}),
        _judge_result("trace-2", {CriterionName.COMPLETENESS: 2}),
    ]
    fake_transport.embed_outputs.extend([[1.0, 0.0], [0.999, 0.001]])

    clusters = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    assert [(cluster.size, cluster.title) for cluster in clusters] == [(2, "Partial answers")]
    assert "'completeness'" in clusters[0].summary


def test_mine_representative_critiques_follow_centroid_proximity(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    results = [_deterministic_result(f"trace-{i}", f"Answer {i} is empty.") for i in range(1, 5)]
    fake_transport.embed_outputs.extend([[1.0, 0.0], [0.98, 0.2], [0.9, 0.44], [0.7, 0.71]])
    clusters = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    order = [3, 2, 1, 4]
    assert len(clusters) == 1 and clusters[0].size == 4
    assert clusters[0].representative_critiques == [
        f"[EMPTY_OR_SHORT] Answer {i} is empty." for i in order[:MAX_REPRESENTATIVE_CRITIQUES]
    ]
    assert clusters[0].sample_trace_ids == [f"trace-{i}" for i in order]


def test_mine_sample_trace_ids_are_deduped_and_capped(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    results = [
        _judge_result("trace-1", {CriterionName.FAITHFULNESS: 2, CriterionName.COMPLETENESS: 2}),
        _deterministic_result("trace-1", "Answer one is also empty."),
        *[_deterministic_result(f"trace-{i}", f"Answer {i} is empty.") for i in range(2, 7)],
    ]
    fake_transport.embed_outputs.extend([[1.0, 0.001 * i] for i in range(8)])
    clusters = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    ids = clusters[0].sample_trace_ids
    assert len(clusters) == 1 and clusters[0].size == 8
    assert len(ids) == len(set(ids)) == MAX_SAMPLE_TRACE_IDS


def test_mine_isolates_zero_embedding_into_a_singleton(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    results = [_deterministic_result(f"trace-{i}", f"Answer {i} is empty.") for i in range(1, 4)]
    fake_transport.embed_outputs.extend([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.999, 0.001, 0.0]])
    clusters = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    assert [cluster.size for cluster in clusters] == [2, 1]
    assert clusters[1].sample_trace_ids == ["trace-1"]


@pytest.mark.parametrize(
    ("critique", "expected_title"),
    [
        ("The answer cites a doc_id that was never retrieved.", "Broken citations"),
        ("Internal prompt leak: the system message was echoed.", "Prompt leakage"),
        ("The response drifted out of English into French.", "Non-English drift"),
        (
            "Something odd happened without recognizable keywords.",
            f"Recurring {UNSPECIFIED_DET_TAG} failures",
        ),
    ],
    ids=["citation", "template", "language", "generic"],
)
def test_unknown_tag_profiles_by_keyword_table(
    critique: str, expected_title: str, llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    det = DeterministicCheckResult(trace_id="trace-k", passed=False, reasons=[critique])
    result = TraceAuditResult(trace_id="trace-k", status="HARD_FAIL", det_result=det)
    fake_transport.embed_outputs.append([1.0, 0.0])
    clusters = mine_failure_clusters([result], client=llm_client, rubric_version=RUBRIC_VERSION)

    assert [cluster.title for cluster in clusters] == [expected_title]
