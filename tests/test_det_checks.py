from __future__ import annotations

import pytest

from rag_rubric_miner.det_checks import (
    MAX_ANSWER_LENGTH,
    check_empty_or_short,
    check_length_exceeded,
    run_deterministic_checks,
)
from rag_rubric_miner.schemas import ContextChunk, DetErrorCode, RagTrace

CLEAN_ANSWER = "Refunds are available within 30 days of purchase [doc_1]."


def _trace(answer: str, doc_ids: tuple[str, ...] = ("doc_1",)) -> RagTrace:
    return RagTrace(
        trace_id="trace-001",
        question="What is the refund window?",
        retrieved_contexts=[
            ContextChunk(doc_id=doc_id, text=f"Policy text for {doc_id}.") for doc_id in doc_ids
        ],
        model_answer=answer,
    )


# --- Happy path ---


def test_clean_english_answer_with_valid_citation_passes() -> None:
    result = run_deterministic_checks(_trace(CLEAN_ANSWER, ("doc_1", "doc_2")))

    assert result.trace_id == "trace-001"
    assert result.passed is True
    assert result.error_codes == []
    assert result.reasons == []


def test_result_is_deterministic_across_repeated_runs() -> None:
    trace = _trace(CLEAN_ANSWER)

    assert run_deterministic_checks(trace) == run_deterministic_checks(trace)


# --- EMPTY_OR_SHORT ---


@pytest.mark.parametrize("answer", ["", "   ", " \n\t  "])
def test_empty_or_whitespace_only_answer_is_hard_fail(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.passed is False
    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT]


def test_empty_or_short_length_boundaries() -> None:
    assert check_empty_or_short("123456789") is not None
    assert check_empty_or_short("1234567890") is None
    assert run_deterministic_checks(_trace("123456789")).passed is False
    assert run_deterministic_checks(_trace("1234567890")).passed is True


def test_short_answer_skips_drift_and_required_citation_checks() -> None:
    result = run_deterministic_checks(_trace("Short", ("doc_1",)), require_citations=True)

    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT]
    assert len(result.reasons) == 1


def test_empty_answer_skips_drift_and_required_citation_checks() -> None:
    result = run_deterministic_checks(_trace("", ("doc_1",)), require_citations=True)

    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT]
    assert len(result.reasons) == 1


def test_short_non_english_answer_skips_drift_check() -> None:
    result = run_deterministic_checks(_trace("Привет"))

    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT]


def test_short_answer_still_reports_template_leak() -> None:
    result = run_deterministic_checks(_trace("<s> hi"))

    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT, DetErrorCode.TEMPLATE_LEAK]
    assert len(result.reasons) == 2


def test_short_answer_still_reports_nonexistent_citation() -> None:
    result = run_deterministic_checks(_trace("[doc_99]", ("doc_1",)))

    assert result.error_codes == [DetErrorCode.EMPTY_OR_SHORT, DetErrorCode.INVALID_CITATION]


# --- LENGTH_EXCEEDED ---


def test_length_budget_boundary() -> None:
    at_budget = "word " * 10  # exactly 50 characters
    over_budget = at_budget + "x"

    assert check_length_exceeded(at_budget, max_length=50) is None
    assert check_length_exceeded(over_budget, max_length=50) is not None

    result = run_deterministic_checks(_trace(over_budget), max_chars=50)
    assert result.error_codes == [DetErrorCode.LENGTH_EXCEEDED]


def test_default_length_budget_flags_runaway_generation() -> None:
    runaway = "refund policy detail " * 300  # ~6300 chars, above default budget
    assert len(runaway) > MAX_ANSWER_LENGTH

    result = run_deterministic_checks(_trace(runaway))
    assert result.error_codes == [DetErrorCode.LENGTH_EXCEEDED]


# --- Combined behaviour ---


def test_multiple_error_codes_are_accumulated() -> None:
    result = run_deterministic_checks(_trace("<|im_start|>Refunds? [doc_99]", ("doc_1",)))

    assert result.passed is False
    assert result.error_codes == [DetErrorCode.INVALID_CITATION, DetErrorCode.TEMPLATE_LEAK]
    assert len(result.reasons) == 2
