"""Offline tests for Stage 3 failure extraction and the critique-embedding invariant."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, Protocol

import pytest

from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.miner import (
    UNSPECIFIED_DET_TAG,
    embed_critiques,
    extract_failures,
    mine_failure_clusters,
)
from rag_rubric_miner.schemas import (
    ContextChunk,
    CriterionJudgement,
    CriterionName,
    DeterministicCheckResult,
    DetErrorCode,
    FailureItem,
    FailureSource,
    JudgeVerdict,
    RagTrace,
    ScoreValue,
    TraceAuditResult,
)

RUBRIC_VERSION: Final[str] = "rag_qa_v1"
QUESTION_MARKER: Final[str] = "QUESTION-MARKER: how long is the refund window?"
LENGTH_FALLBACK: Final[str] = (
    "[LENGTH_EXCEEDED] deterministic check LENGTH_EXCEEDED failed without a reason."
)
REASONING: Final[str] = "The answer asserts a claim the retrieved chunk never makes."
Scores = Mapping[CriterionName, ScoreValue]
Status = Literal["PASS", "HARD_FAIL", "RUBRIC_FAIL"]


class EmbedCall(Protocol):
    """Read-only view of one recorded transport call."""

    kind: str
    model: str
    payload: str


class ScriptedTransport(Protocol):
    """Typed view of ``conftest.FakeTransport`` without importing conftest here."""

    embed_outputs: list[list[float] | Exception]
    calls: list[EmbedCall]


def _scores(*scores: ScoreValue) -> dict[CriterionName, ScoreValue]:
    return dict(zip(CriterionName, scores, strict=True))


def _critique(tag: str, detail: str) -> tuple[str, str]:
    return (f"[{tag}] {detail}", tag)


def _audit_result(
    trace_id: str,
    status: Status,
    *,
    codes: Sequence[DetErrorCode] = (),
    reasons: Sequence[str] = (),
    scores: Scores | None = None,
) -> TraceAuditResult:
    det = DeterministicCheckResult(
        trace_id=trace_id, passed=not codes, error_codes=list(codes), reasons=list(reasons)
    )
    verdict = None
    if scores is not None:
        verdict = JudgeVerdict(
            trace_id=trace_id,
            rubric_version=RUBRIC_VERSION,
            judgements=[
                CriterionJudgement(criterion=name, reasoning=REASONING, score=scores[name])
                for name in CriterionName
                if name in scores
            ],
            passed=all(score >= 2 for score in scores.values()),
        )
    return TraceAuditResult(trace_id=trace_id, status=status, det_result=det, judge_verdict=verdict)


@pytest.mark.parametrize(
    ("codes", "reasons", "expected"),
    [
        pytest.param(
            [DetErrorCode.EMPTY_OR_SHORT],
            ["Answer is empty."],
            [("[EMPTY_OR_SHORT] Answer is empty.", "EMPTY_OR_SHORT")],
            id="single-code",
        ),
        pytest.param(
            [DetErrorCode.INVALID_CITATION, DetErrorCode.TEMPLATE_LEAK],
            ["Cites a doc_id never retrieved.", "System prompt leaked into the answer."],
            [
                ("[INVALID_CITATION] Cites a doc_id never retrieved.", "INVALID_CITATION"),
                ("[TEMPLATE_LEAK] System prompt leaked into the answer.", "TEMPLATE_LEAK"),
            ],
            id="paired-codes",
        ),
        pytest.param(
            [DetErrorCode.LENGTH_EXCEEDED],
            [],
            [(LENGTH_FALLBACK, "LENGTH_EXCEEDED")],
            id="no-reason",
        ),
        pytest.param(
            [],
            ["Drifted out of English into French."],
            [_critique(UNSPECIFIED_DET_TAG, "Drifted out of English into French.")],
            id="reasons-without-codes",
        ),
        pytest.param(
            [DetErrorCode.NON_ENGLISH_DRIFT],
            ["Drifted out of English into French.", "Unmatched reason without a code."],
            [
                _critique("NON_ENGLISH_DRIFT", "Drifted out of English into French."),
                _critique(UNSPECIFIED_DET_TAG, "Unmatched reason without a code."),
            ],
            id="orphan-reason",
        ),
        pytest.param([], [], [], id="no-details"),
    ],
)
def test_extract_failures_deterministic_table(
    codes: Sequence[DetErrorCode],
    reasons: Sequence[str],
    expected: Sequence[tuple[str, str]],
) -> None:
    result = _audit_result("trace-det", "HARD_FAIL", codes=codes, reasons=reasons)

    items = extract_failures([result])

    assert [(item.critique_text, item.failure_tag) for item in items] == list(expected)
    assert all(item.source is FailureSource.DETERMINISTIC for item in items)
    assert all(item.trace_id == "trace-det" for item in items)


@pytest.mark.parametrize(
    ("status", "codes", "scores", "expected_tags"),
    [
        ("PASS", (), _scores(3, 3, 3), []),
        ("PASS", (), _scores(3, 2, 3), ["completeness"]),
        ("PASS", (), _scores(2, 2, 2), ["faithfulness", "completeness", "abstention"]),
        ("RUBRIC_FAIL", (), _scores(1, 3, 2), ["faithfulness", "abstention"]),
        ("HARD_FAIL", (DetErrorCode.TEMPLATE_LEAK,), None, ["TEMPLATE_LEAK"]),
        (
            "HARD_FAIL",
            (DetErrorCode.EMPTY_OR_SHORT,),
            _scores(3, 3, 1),
            ["EMPTY_OR_SHORT", "abstention"],
        ),
    ],
    ids=["clean", "partial", "all-partial", "rubric-fail", "hard-fail", "mixed"],
)
def test_extract_failures_judge_and_status_table(
    status: Status, codes: Sequence[DetErrorCode], scores: Scores | None, expected_tags: list[str]
) -> None:
    result = _audit_result("trace-a", status, codes=codes, scores=scores)

    items = extract_failures([result])
    judge_items = [item for item in items if item.source is FailureSource.JUDGE]

    assert extract_failures([]) == []
    assert [item.failure_tag for item in items] == expected_tags
    assert all(item.critique_text == f"[{item.failure_tag}] {REASONING}" for item in judge_items)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_embed_critiques_sends_each_critique_once(
    count: int, llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    items = [
        FailureItem(
            trace_id=f"trace-{index}",
            source=FailureSource.JUDGE,
            failure_tag="completeness",
            critique_text=f"[completeness] Case {index} leaves the second part unanswered.",
        )
        for index in range(count)
    ]
    fake_transport.embed_outputs.extend([[float(index), 1.0] for index in range(count)])

    vectors = embed_critiques(items, client=llm_client, rubric_version=RUBRIC_VERSION)

    assert vectors == [[float(index), 1.0] for index in range(count)]
    assert [call.payload for call in fake_transport.calls] == [item.critique_text for item in items]
    assert [(call.kind, call.model) for call in fake_transport.calls] == [
        ("embed", "embedding-2")
    ] * count


def test_mine_never_embeds_the_user_question(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    trace = RagTrace(
        trace_id="trace-question",
        question=QUESTION_MARKER,
        retrieved_contexts=[ContextChunk(doc_id="doc_a", text="Refunds take 30 days.")],
        model_answer="Refunds take 30 days [doc_a].",
    )
    result = _audit_result(trace.trace_id, "PASS", scores=_scores(3, 2, 3))
    fake_transport.embed_outputs.append([1.0, 0.0])

    clusters = mine_failure_clusters([result], client=llm_client, rubric_version=RUBRIC_VERSION)

    payloads = [call.payload for call in fake_transport.calls]
    assert payloads == [f"[completeness] {REASONING}"]
    assert all(QUESTION_MARKER not in payload for payload in payloads)
    assert [cluster.size for cluster in clusters] == [1]


def test_mining_twice_reuses_the_cache_and_keeps_cluster_order(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    leaked = _audit_result(
        "trace-c",
        "HARD_FAIL",
        codes=[DetErrorCode.TEMPLATE_LEAK],
        reasons=["System prompt leaked into the answer."],
    )
    results = [leaked, _audit_result("trace-a", "PASS", scores=_scores(1, 3, 3))]
    fake_transport.embed_outputs.extend([[1.0, 0.0], [0.0, 1.0]])

    first = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)
    second = mine_failure_clusters(results, client=llm_client, rubric_version=RUBRIC_VERSION)

    assert len(fake_transport.calls) == 2
    assert first == second
    assert [cluster.sample_trace_ids for cluster in first] == [["trace-c"], ["trace-a"]]


def test_mine_makes_no_llm_calls_without_failures(
    llm_client: LlmClient, fake_transport: ScriptedTransport
) -> None:
    clean = _audit_result("trace-ok", "PASS", scores=_scores(3, 3, 3))

    assert mine_failure_clusters([], client=llm_client, rubric_version=RUBRIC_VERSION) == []
    assert mine_failure_clusters([clean], client=llm_client, rubric_version=RUBRIC_VERSION) == []
    assert fake_transport.calls == []
