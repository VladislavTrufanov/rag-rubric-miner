"""Offline tests for the SQLite SHA-256 cache (``cache.py``)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rag_rubric_miner.cache import (
    CacheClosedError,
    CacheError,
    CacheKind,
    SqliteCache,
    make_cache_key,
    normalize_text,
)
from rag_rubric_miner.schemas import CriterionJudgement, CriterionName, JudgeResponsePayload

JUDGE_MODEL = "gemma-4-31b-it"
EMBED_MODEL = "embedding-2"
RUBRIC = "rag_qa_v1"
PROMPT = "Judge this trace.\nQuestion: What is the refund window?"


def _payload() -> JudgeResponsePayload:
    return JudgeResponsePayload(
        judgements=[
            CriterionJudgement(criterion=c, reasoning=f"{c.value} fits context.", score=3)
            for c in CriterionName
        ]
    )


def _key(
    request: str = PROMPT,
    *,
    kind: CacheKind = CacheKind.JUDGE,
    model: str = JUDGE_MODEL,
    rubric: str = RUBRIC,
) -> str:
    return make_cache_key(kind=kind, request=request, model=model, rubric_version=rubric)


def _sql(db_path: Path, sql: str) -> str:
    connection = sqlite3.connect(db_path)
    try:
        with connection:
            row = connection.execute(sql).fetchone()
    finally:
        connection.close()
    return "" if row is None else str(row[0])


# --- Round-trip ---


def test_judge_round_trip_keeps_field_order(cache: SqliteCache, cache_db_path: Path) -> None:
    payload = _payload()

    cache.put_judge_response("k", payload, model=JUDGE_MODEL, rubric_version=RUBRIC)
    stored = cache.get_judge_response("k")
    payload_json = _sql(cache_db_path, "SELECT payload_json FROM judge_cache")

    assert stored == payload
    assert stored is not payload
    assert payload_json.index('"reasoning"') < payload_json.index('"score"')


def test_embedding_round_trip_is_bit_exact(cache: SqliteCache) -> None:
    vector = [0.1, 1 / 3, -0.0, 1e-300, 1e300]

    cache.put_embedding("k", vector, model=EMBED_MODEL, rubric_version=RUBRIC)

    assert cache.get_embedding("k") == vector


def test_missing_keys_return_none_and_put_overwrites(cache: SqliteCache) -> None:
    assert cache.get_judge_response("absent") is None
    assert cache.get_embedding("absent") is None

    cache.put_embedding("k", [1.0], model=EMBED_MODEL, rubric_version=RUBRIC)
    cache.put_embedding("k", [2.0, 3.0], model=EMBED_MODEL, rubric_version="rag_qa_v2")

    assert cache.get_embedding("k") == [2.0, 3.0]


def test_entries_survive_reopen_and_are_visible_to_second_instance(cache_db_path: Path) -> None:
    with SqliteCache(cache_db_path) as writer:
        writer.put_judge_response("j", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)
        writer.put_embedding("e", [0.5, 0.25], model=EMBED_MODEL, rubric_version=RUBRIC)

        with SqliteCache(cache_db_path) as reader:
            assert reader.get_embedding("e") == [0.5, 0.25]

    with SqliteCache(cache_db_path) as reopened:
        assert reopened.get_judge_response("j") == _payload()


def test_judge_and_embedding_storage_are_isolated(cache: SqliteCache) -> None:
    cache.put_judge_response("shared", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)

    assert cache.get_embedding("shared") is None

    cache.put_embedding("shared", [1.0, 0.0], model=EMBED_MODEL, rubric_version=RUBRIC)

    assert cache.get_judge_response("shared") == _payload()
    assert cache.get_embedding("shared") == [1.0, 0.0]


# --- Key derivation ---


def test_key_ignores_cosmetic_whitespace_and_crlf() -> None:
    assert _key(request="Prompt  \r\n") == _key(request="Prompt")
    assert _key(request="\u00a0Prompt\t") == _key(request="Prompt")
    assert _key(request="cafe\u0301") == _key(request="caf\u00e9")
    assert normalize_text("  a \t b \r\n\r\n c  ") == "a b\n\nc"
    assert normalize_text("a b\n\nc") == "a b\n\nc"


def test_key_changes_with_model_rubric_and_kind() -> None:
    baseline = _key()

    assert baseline != _key(model="gemma-4-27b-it")
    assert baseline != _key(rubric="rag_qa_v2")
    assert baseline != _key(kind=CacheKind.EMBEDDING)
    assert baseline != _key(kind=CacheKind.EMBEDDING, model=EMBED_MODEL)


def test_key_is_case_sensitive_and_a_stable_sha256_hex_digest() -> None:
    key = _key()

    assert key != _key(request="prompt")
    assert len(key) == 64
    assert key == key.lower()
    assert all(char in "0123456789abcdef" for char in key)
    assert key == _key()


def test_key_has_no_delimiter_collisions() -> None:
    left = make_cache_key(kind=CacheKind.JUDGE, request="a|b", model="m", rubric_version="c")
    right = make_cache_key(kind=CacheKind.JUDGE, request="a", model="m", rubric_version="b|c")

    assert left != right


# --- Corruption and validation ---


def test_corrupt_rows_are_cache_misses(cache: SqliteCache, cache_db_path: Path) -> None:
    cache.put_judge_response("j", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)
    cache.put_embedding("e", [1.0, 2.0], model=EMBED_MODEL, rubric_version=RUBRIC)
    _sql(cache_db_path, "UPDATE judge_cache SET payload_json = '{oops'")
    _sql(cache_db_path, "UPDATE embedding_cache SET vector_blob = X'00'")

    assert cache.get_judge_response("j") is None
    assert cache.get_embedding("e") is None

    cache.put_judge_response("j", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)

    assert cache.get_judge_response("j") == _payload()


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"judgements": []}',
        '{"judgements": [{"criterion": "faithfulness", "reasoning": "short", "score": 3}]}',
        '{"judgements": [{"criterion": "faithfulness", "reasoning": "long enough", "score": 4}]}',
        '{"judgements": [{"criterion": "faithfulness", "reasoning": "long enough",'
        ' "score": 3, "confidence": 0.9}]}',
    ],
    ids=["empty-list", "short-reasoning", "score-out-of-range", "extra-field"],
)
def test_schema_violating_judge_json_is_a_cache_miss(
    cache: SqliteCache, cache_db_path: Path, bad_json: str
) -> None:
    cache.put_judge_response("k", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)
    _sql(cache_db_path, f"UPDATE judge_cache SET payload_json = '{bad_json}'")

    assert cache.get_judge_response("k") is None


@pytest.mark.parametrize(
    "bad_vector",
    [[], [float("nan")], [1.0, float("inf")], [float("-inf")]],
    ids=["empty", "nan", "inf", "neg-inf"],
)
def test_put_embedding_rejects_invalid_vectors(cache: SqliteCache, bad_vector: list[float]) -> None:
    with pytest.raises(ValueError):
        cache.put_embedding("k", bad_vector, model=EMBED_MODEL, rubric_version=RUBRIC)

    assert cache.get_embedding("k") is None


# --- Lifecycle and errors ---


def test_init_creates_parent_directories_and_rejects_a_directory(tmp_path: Path) -> None:
    cache_db_path = tmp_path / "nested" / "dir" / "cache.sqlite3"

    with SqliteCache(cache_db_path) as cache:
        cache.put_embedding("k", [1.0], model=EMBED_MODEL, rubric_version=RUBRIC)

    assert cache_db_path.is_file()

    directory = tmp_path / "not_a_database"
    directory.mkdir()

    with pytest.raises(CacheError):
        SqliteCache(directory)


def test_unsupported_schema_version_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "versioned.sqlite3"
    _sql(db_path, "PRAGMA user_version = 99")

    with pytest.raises(CacheError):
        SqliteCache(db_path)


def test_close_is_idempotent_and_blocks_further_use(cache_db_path: Path) -> None:
    cache = SqliteCache(cache_db_path)
    cache.close()
    cache.close()

    with pytest.raises(CacheClosedError):
        cache.get_judge_response("k")
    with pytest.raises(CacheClosedError):
        cache.clear()


def test_context_manager_closes_on_error(cache_db_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"), SqliteCache(cache_db_path) as cache:
        raise RuntimeError("boom")

    with pytest.raises(CacheClosedError):
        cache.clear()


def test_clear_reports_deleted_rows(cache: SqliteCache) -> None:
    cache.put_judge_response("a", _payload(), model=JUDGE_MODEL, rubric_version=RUBRIC)
    cache.put_embedding("b", [1.0], model=EMBED_MODEL, rubric_version=RUBRIC)

    assert cache.clear() == 2
    assert cache.clear() == 0
    assert cache.get_judge_response("a") is None
