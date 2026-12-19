"""Stage 1 deterministic gate: zero-cost structural checks on RAG traces.

Every check is a pure function returning a failure reason (str) or None.
``run_deterministic_checks`` aggregates every failure into a result model.
"""

from __future__ import annotations

import json
import logging
import re

from rag_rubric_miner.schemas import DeterministicCheckResult, DetErrorCode, RagTrace

logger = logging.getLogger(__name__)

MIN_ANSWER_LENGTH = 10
MAX_ANSWER_LENGTH = 4000
NON_LATIN_RATIO_THRESHOLD = 0.20
MIN_TOKENS_FOR_DRIFT_CHECK = 5
MIN_FOREIGN_STOPWORD_HITS = 3
MIN_ISOLATED_FOREIGN_HITS = 2

# Letters above this code point belong to non-Latin scripts (Cyrillic, CJK, ...).
_LATIN_EXTENDED_MAX_CODEPOINT = 0x024F

_CITATION_GROUP_RE = re.compile(r"\[([^\[\]]+)\](?!\()")
_CITATION_SPLIT_RE = re.compile(r"[,;]")
# Only known chunk-ID prefixes count, so code like items[0] is never a citation.
_CITATION_PREFIXES = ("doc_", "chunk_", "source_", "ref_")

_TEMPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unrendered Jinja/Mustache placeholder", re.compile(r"\{\{[^{}]*\}\}")),
    (
        "unrendered prompt placeholder",
        re.compile(
            r"\{(?:context|contexts|question|query|user_prompt|system_prompt|"
            r"retrieved_contexts|model_answer|answer)\}",
            re.IGNORECASE,
        ),
    ),
    ("chat template control token", re.compile(r"<\|[a-z_]+\|>")),
    ("chat template control token", re.compile(r"</?(?:start_of_turn|end_of_turn)>")),
    ("chat template control token", re.compile(r"\[/?INST\]|<<?/?SYS>>|</?s>")),
    ("raw stacktrace artifact", re.compile(r"Traceback \(most recent call last\):")),
    ("raw stacktrace artifact", re.compile(r'File "[^"]+", line \d+')),
)

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# High-frequency function words for the lightweight language-drift heuristic.
# Ambiguous words that are common in English ("die", "was", "will", "in",
# "pour", "plus", "as", "no", "man") are deliberately kept out of the foreign set.
_ENGLISH_STOPWORDS_TEXT = """
a about after all also am an and any are as at be because been before being between both
but by can could did do does during each for from further had has have he her here him
his how if in into is it its just me more most my no not of on once only or other our out
over own same she should so some such than that the their them then there these they this
those through to too under up us very was we were what when where which who why will with
would you your
"""

_NON_ENGLISH_STOPWORDS_TEXT = (
    # German
    "aber auch auf aus bei dass dem den der des diese dieser dieses durch ein eine einem "
    "einen für ist kann mit muss nach nicht noch nur oder schon sehr sich sind über und "
    "von werden wurde zum zur zwischen "
    # French
    "au aux avec ce ces cet cette chez comme dans donc du elle est être fait il la le les "
    "leur leurs mais nous où par pas que qui sans selon sont sous sur tous tout toute un "
    "une vers vous "
    # Spanish
    "al como con cuando del desde donde el en entre es esta están este estos estas está fue "
    "hasta hay las lo los más muy para pero por porque se sin sobre son su sus también "
    "tiene una uno "
    # Italian
    "alla alle allo anche che dei del della delle dello fra gli il lo molto nel nella non "
    "perché più questa questi questo senza sono stato tra è "
    # Portuguese
    "das dos em estão foi foram isso isto mas muito não os são sem seu seus sua suas um"
)

_ENGLISH_STOPWORDS = frozenset(_ENGLISH_STOPWORDS_TEXT.split())
_NON_ENGLISH_STOPWORDS = frozenset(_NON_ENGLISH_STOPWORDS_TEXT.split())


def check_empty_or_short(answer: str, min_length: int = MIN_ANSWER_LENGTH) -> str | None:
    """Fail when the stripped answer is empty or shorter than ``min_length`` chars."""
    stripped = answer.strip()
    if len(stripped) < min_length:
        return f"Answer is empty or too short: {len(stripped)} chars < {min_length} minimum."
    return None


def check_length_exceeded(answer: str, max_length: int = MAX_ANSWER_LENGTH) -> str | None:
    """Fail when the answer exceeds the character budget (runaway generation)."""
    if len(answer) > max_length:
        return f"Answer length {len(answer)} chars exceeds maximum budget of {max_length}."
    return None


def _extract_citations(answer: str, valid_doc_ids: frozenset[str]) -> set[str]:
    citations: set[str] = set()
    for group in _CITATION_GROUP_RE.findall(answer):
        for raw_token in _CITATION_SPLIT_RE.split(group):
            token = raw_token.strip()
            if token and (token in valid_doc_ids or token.lower().startswith(_CITATION_PREFIXES)):
                citations.add(token)
    return citations


def check_invalid_citations(
    answer: str,
    valid_doc_ids: set[str],
    require_citations: bool = False,
) -> str | None:
    """Fail on citations to unknown chunk IDs or on missing required citations."""
    valid = frozenset(valid_doc_ids)
    cited = _extract_citations(answer, valid)
    invalid = sorted(cited - valid)
    if invalid:
        return f"Answer cites chunk IDs missing from retrieved_contexts: {', '.join(invalid)}."
    if require_citations and not (cited & valid):
        return "Answer omits a required citation to a retrieved context chunk."
    return None


def _is_raw_json_payload(answer: str) -> bool:
    candidate = answer.strip()
    lines = candidate.splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
        candidate = "\n".join(lines[1:-1]).strip()
    if not candidate or candidate[0] not in "{[":
        return False
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, (dict, list))


def check_template_leak(answer: str) -> str | None:
    """Fail on unrendered placeholders, chat tokens, stacktraces, raw JSON payloads."""
    for label, pattern in _TEMPLATE_PATTERNS:
        match = pattern.search(answer)
        if match is not None:
            return f"Template leak detected ({label}): '{match.group(0)}'."
    if _is_raw_json_payload(answer):
        return "Template leak detected: raw JSON payload emitted as user-facing answer."
    return None


def _script_drift_reason(answer: str, threshold: float) -> str | None:
    letters = [char for char in answer if char.isalpha()]
    if not letters:
        return None
    non_latin = sum(1 for char in letters if ord(char) > _LATIN_EXTENDED_MAX_CODEPOINT)
    ratio = non_latin / len(letters)
    if ratio > threshold:
        return (
            f"Non-English script drift: {ratio:.0%} of letters are non-Latin "
            f"(threshold {threshold:.0%})."
        )
    return None


def _stopword_drift_reason(answer: str, min_tokens: int) -> str | None:
    tokens = [word for word in _WORD_RE.findall(answer.lower()) if len(word) >= 2]
    if len(tokens) < min_tokens:
        return None
    english_hits = sum(1 for token in tokens if token in _ENGLISH_STOPWORDS)
    foreign_hits = sum(1 for token in tokens if token in _NON_ENGLISH_STOPWORDS)
    dominates = foreign_hits >= MIN_FOREIGN_STOPWORD_HITS and foreign_hits > english_hits
    isolated = foreign_hits >= MIN_ISOLATED_FOREIGN_HITS and english_hits == 0
    if dominates or isolated:
        return (
            f"Non-English language drift: {foreign_hits} foreign stopwords vs "
            f"{english_hits} English stopwords."
        )
    return None


def check_non_english_drift(
    answer: str,
    non_latin_ratio_threshold: float = NON_LATIN_RATIO_THRESHOLD,
    min_tokens: int = MIN_TOKENS_FOR_DRIFT_CHECK,
) -> str | None:
    """Fail when the answer drifts out of English (script or stopword heuristic)."""
    script_reason = _script_drift_reason(answer, non_latin_ratio_threshold)
    if script_reason is not None:
        return script_reason
    return _stopword_drift_reason(answer, min_tokens)


def run_deterministic_checks(
    trace: RagTrace,
    max_chars: int = MAX_ANSWER_LENGTH,
    require_citations: bool = False,
) -> DeterministicCheckResult:
    """Run all Stage 1 checks on a trace and aggregate every detected failure.

    Short answers skip only drift and missing-citation checks, not leaks or ID checks.
    """
    answer = trace.model_answer
    short_reason = check_empty_or_short(answer)
    is_short = short_reason is not None

    error_codes: list[DetErrorCode] = []
    reasons: list[str] = []
    if short_reason is not None:
        error_codes.append(DetErrorCode.EMPTY_OR_SHORT)
        reasons.append(short_reason)

    valid_doc_ids = {chunk.doc_id for chunk in trace.retrieved_contexts}
    checks: tuple[tuple[DetErrorCode, str | None], ...] = (
        (DetErrorCode.LENGTH_EXCEEDED, check_length_exceeded(answer, max_length=max_chars)),
        (
            DetErrorCode.INVALID_CITATION,
            check_invalid_citations(
                answer,
                valid_doc_ids,
                require_citations=require_citations and not is_short,
            ),
        ),
        (DetErrorCode.TEMPLATE_LEAK, check_template_leak(answer)),
    )
    if not is_short:
        checks = (*checks, (DetErrorCode.NON_ENGLISH_DRIFT, check_non_english_drift(answer)))

    for error_code, reason in checks:
        if reason is not None:
            error_codes.append(error_code)
            reasons.append(reason)

    if error_codes:
        logger.info(
            "Trace %s failed Stage 1 with codes: %s",
            trace.trace_id,
            ", ".join(code.value for code in error_codes),
        )

    return DeterministicCheckResult(
        trace_id=trace.trace_id,
        passed=not error_codes,
        error_codes=error_codes,
        reasons=reasons,
    )
