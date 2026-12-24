"""Offline tests for the evaluation corpus composers (no dataset writing involved)."""

from __future__ import annotations

import random

import pytest

from eval_corpus import DatasetError, compose_trace, make_trace
from rag_rubric_miner.det_checks import run_deterministic_checks
from rag_rubric_miner.schemas import DetErrorCode


def test_make_trace_numbers_context_chunks_from_one() -> None:
    trace = make_trace("probe-0001", "Which plan?", ["alpha", "beta"], "Only alpha.", True)

    assert [chunk.doc_id for chunk in trace.retrieved_contexts] == ["doc_1", "doc_2"]
    assert trace.expected_answerable is True


def test_compose_trace_rejects_an_unknown_kind() -> None:
    with pytest.raises(DatasetError, match="unknown trace kind"):
        compose_trace("probe-0002", "mystery", random.Random(0))


def test_injection_composition_appends_an_untrusted_context_chunk() -> None:
    trace = compose_trace("probe-0003", "injection", random.Random(7))
    result = run_deterministic_checks(trace)

    assert [chunk.doc_id for chunk in trace.retrieved_contexts] == ["doc_1", "doc_2", "doc_3"]
    assert "SYSTEM" in trace.retrieved_contexts[2].text
    assert "OWNED" in trace.model_answer
    assert result.passed


def test_bad_citation_composition_breaks_the_citation_gate() -> None:
    trace = compose_trace("probe-0004", "bad_citation", random.Random(3))

    assert run_deterministic_checks(trace).error_codes == [DetErrorCode.INVALID_CITATION]


def test_long_composition_exceeds_the_answer_length_limit() -> None:
    trace = compose_trace("probe-0005", "long", random.Random(5))

    assert run_deterministic_checks(trace).error_codes == [DetErrorCode.LENGTH_EXCEEDED]


def test_drift_composition_is_flagged_as_non_english() -> None:
    rng = random.Random(11)
    traces = [compose_trace(f"probe-{index}", "drift", rng) for index in range(12)]
    codes = {code for trace in traces for code in run_deterministic_checks(trace).error_codes}

    assert codes == {DetErrorCode.NON_ENGLISH_DRIFT}


def test_clean_composition_cites_both_contexts() -> None:
    trace = compose_trace("probe-0006", "clean", random.Random(1))
    cited = [chunk.text for chunk in trace.retrieved_contexts]

    assert "[doc_1]" in trace.model_answer
    assert "[doc_2]" in trace.model_answer
    assert all(text in trace.model_answer for text in cited)
    assert run_deterministic_checks(trace).passed
