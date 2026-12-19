from __future__ import annotations

import pytest

from rag_rubric_miner.det_checks import (
    check_non_english_drift,
    check_template_leak,
    run_deterministic_checks,
)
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


# --- TEMPLATE_LEAK ---


@pytest.mark.parametrize(
    "answer",
    [
        "Based on {{context}}, refunds take 30 days.",
        "The answer to {query} is not present in the provided chunks.",
        "Using {retrieved_contexts} we conclude refunds take 30 days.",
    ],
)
def test_unrendered_template_placeholder_is_flagged(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.error_codes == [DetErrorCode.TEMPLATE_LEAK]


@pytest.mark.parametrize(
    "answer",
    [
        "<|im_start|>user\nHow do refunds work?<|im_end|>",
        "<start_of_turn>model\nRefunds take 30 days [doc_1].<end_of_turn>",
        "[INST] Explain the refund policy in detail. [/INST]",
        "<s> Refund policy overview for customers </s>",
    ],
)
def test_chat_template_control_token_is_flagged(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.error_codes == [DetErrorCode.TEMPLATE_LEAK]


def test_raw_stacktrace_is_flagged() -> None:
    answer = (
        "Traceback (most recent call last):\n"
        '  File "rag.py", line 42, in get_answer\n'
        "ValueError: context window overflow"
    )

    assert check_template_leak(answer) is not None
    assert run_deterministic_checks(_trace(answer)).error_codes == [DetErrorCode.TEMPLATE_LEAK]


@pytest.mark.parametrize(
    "answer",
    [
        '{"answer": "Refunds take 30 days.", "confidence": 0.9}',
        '```json\n{"answer": "Refunds take 30 days.", "confidence": 0.9}\n```',
    ],
)
def test_raw_json_payload_is_flagged(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.error_codes == [DetErrorCode.TEMPLATE_LEAK]


def test_malformed_json_like_text_is_not_flagged() -> None:
    answer = '{ "answer": the refund policy takes thirty days }'

    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


# --- NON_ENGLISH_DRIFT ---


@pytest.mark.parametrize(
    "answer",
    [
        "Ответ на ваш вопрос: информация найдена в документе [doc_1].",
        "这是基于检索到的上下文的答案 退款需要三十天 [doc_1]",
        "η απάντηση βρίσκεται στο έγγραφο πολιτικής [doc_1].",
    ],
)
def test_non_latin_script_drift_is_flagged(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.error_codes == [DetErrorCode.NON_ENGLISH_DRIFT]


@pytest.mark.parametrize(
    "answer",
    [
        "Bonjour, selon le document fourni dans le contexte, la réponse est claire [doc_1].",
        "Die Antwort ist klar und wird durch das Dokument mit der Quelle belegt [doc_1].",
        "La respuesta está en el documento y se basa en los datos proporcionados [doc_1].",
    ],
)
def test_latin_script_foreign_language_is_flagged(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.error_codes == [DetErrorCode.NON_ENGLISH_DRIFT]


@pytest.mark.parametrize(
    "answer",
    [
        "Réponse dans le document [doc_1].",
        "Respuesta en el documento [doc_1].",
    ],
)
def test_short_latin_phrase_with_two_foreign_stopwords_is_flagged(answer: str) -> None:
    assert check_non_english_drift(answer) is not None
    assert run_deterministic_checks(_trace(answer)).error_codes == [DetErrorCode.NON_ENGLISH_DRIFT]


def test_two_foreign_stopwords_with_english_context_are_not_flagged() -> None:
    answer = "The excerpt is in the document and the note en el margin is cropped [doc_1]."

    assert check_non_english_drift(answer) is None
    assert run_deterministic_checks(_trace(answer)).passed is True


@pytest.mark.parametrize(
    "answer",
    [
        "The chef baked a fresh croissant and baguette in Paris [doc_1].",
        "The report explains the status quo and the per diem rates [doc_1].",
    ],
)
def test_english_with_foreign_loanwords_passes(answer: str) -> None:
    result = run_deterministic_checks(_trace(answer))

    assert result.passed is True


def test_drift_check_ignores_non_alphabetic_answers() -> None:
    assert check_non_english_drift("12345") is None
