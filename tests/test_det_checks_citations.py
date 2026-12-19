from __future__ import annotations

import pytest

from rag_rubric_miner.det_checks import check_invalid_citations, run_deterministic_checks
from rag_rubric_miner.schemas import ContextChunk, DetErrorCode, RagTrace


def _trace(answer: str, doc_ids: tuple[str, ...] = ("doc_1",)) -> RagTrace:
    return RagTrace(
        trace_id="trace-001",
        question="What is the refund window?",
        retrieved_contexts=[
            ContextChunk(doc_id=doc_id, text=f"Policy text for {doc_id}.") for doc_id in doc_ids
        ],
        model_answer=answer,
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Refunds take 30 days [doc_1].",
        "Refunds take 30 days [doc_1] and disputes take 10 days [doc_2].",
        "Refunds take 30 days [doc_1, doc_2]; disputes follow the same window.",
    ],
)
def test_valid_citation_formats_pass(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer, ("doc_1", "doc_2")))

    assert result.passed is True
    assert result.error_codes == []


def test_nonexistent_citation_is_flagged() -> None:
    result = run_deterministic_checks(
        _trace("Refunds take up to 30 days [doc_99].", ("doc_1", "doc_2", "doc_3")),
    )

    assert result.passed is False
    assert result.error_codes == [DetErrorCode.INVALID_CITATION]
    assert "doc_99" in result.reasons[0]


def test_multiple_invalid_citations_are_all_reported() -> None:
    reason = check_invalid_citations("See [doc_99] and [doc_42] for the refund details.", {"doc_1"})

    assert reason is not None
    assert "doc_99" in reason
    assert "doc_42" in reason


@pytest.mark.parametrize("token", ["doc_99", "chunk_7", "source_2", "ref_3"])
def test_unknown_prefixed_citation_tokens_are_flagged(token: str) -> None:
    answer = f"Refunds take 30 days [{token}] according to the policy excerpt."

    reason = check_invalid_citations(answer, {"doc_1"})

    assert reason is not None
    assert token in reason


@pytest.mark.parametrize(
    "answer",
    [
        "The updater reads item1[cell2] and buffer[0] before the refund window expires.",
        "Access the field via payload[item1] and settings[0] as shown in the excerpt.",
        "The updater copies items[0] into buffer[2] before the refund window expires.",
    ],
)
def test_index_like_brackets_are_not_citations(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


def test_bracketed_unknown_token_without_prefix_is_ignored() -> None:
    answer = "The [Intro] section explains the refund window [doc_1]."

    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


def test_prefixed_token_without_underscore_is_not_a_citation() -> None:
    answer = "Refunds take 30 days [doc1] per the excerpt provided above."

    assert check_invalid_citations(answer, {"doc_1"}) is None


def test_valid_non_prefixed_doc_id_still_counts_as_citation() -> None:
    answer = "Refunds take 30 days [policy]."

    assert check_invalid_citations(answer, {"policy"}, require_citations=True) is None
    assert run_deterministic_checks(_trace(answer, ("policy",))).passed is True


def test_markdown_link_is_not_treated_as_citation() -> None:
    answer = "See [documentation](https://example.com/docs) for refund details."

    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


def test_plain_bracketed_prose_is_not_treated_as_citation() -> None:
    answer = "Refund policy [Note: exceptions apply] is described in the excerpt."

    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


def test_missing_required_citation_is_flagged() -> None:
    answer = "Refunds are available within 30 days of purchase."

    result = run_deterministic_checks(_trace(answer), require_citations=True)

    assert result.error_codes == [DetErrorCode.INVALID_CITATION]
    assert "citation" in result.reasons[0].lower()


def test_uncited_answer_passes_when_citations_are_optional() -> None:
    answer = "Refunds are available within 30 days of purchase."

    result = run_deterministic_checks(_trace(answer), require_citations=False)

    assert result.passed is True
