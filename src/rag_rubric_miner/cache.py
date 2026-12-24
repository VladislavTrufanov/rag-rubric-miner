"""SQLite cache for every external LLM and embedding call.

Keys are SHA-256 digests of the normalised request, model and rubric version
(:func:`make_cache_key`), so cosmetic whitespace shares a row. Judge payloads
are re-validated on read and embeddings are stored as little-endian float64
blobs, so a corrupt row degrades into a cache miss instead of a bad verdict.
"""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import struct
import time
import unicodedata
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from rag_rubric_miner.schemas import JudgeResponsePayload

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Final[int] = 1
DEFAULT_BUSY_TIMEOUT_SECONDS: Final[float] = 5.0

_FIELD_SEPARATOR: Final[str] = "\x1f"

_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS judge_cache (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    created_at REAL NOT NULL
);
"""

_SELECT_JUDGE: Final[str] = "SELECT payload_json FROM judge_cache WHERE cache_key = ?"
_SELECT_EMBEDDING: Final[str] = "SELECT vector_blob FROM embedding_cache WHERE cache_key = ?"
_UPSERT_JUDGE: Final[str] = (
    "INSERT INTO judge_cache (cache_key, model, rubric_version, payload_json, created_at) "
    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(cache_key) DO UPDATE SET model = excluded.model, "
    "rubric_version = excluded.rubric_version, payload_json = excluded.payload_json, "
    "created_at = excluded.created_at"
)
_UPSERT_EMBEDDING: Final[str] = (
    "INSERT INTO embedding_cache (cache_key, model, rubric_version, vector_blob, created_at) "
    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(cache_key) DO UPDATE SET model = excluded.model, "
    "rubric_version = excluded.rubric_version, vector_blob = excluded.vector_blob, "
    "created_at = excluded.created_at"
)
_TABLES: Final[tuple[str, ...]] = ("judge_cache", "embedding_cache")


class CacheError(RuntimeError):
    """Raised when the cache store itself cannot be used."""


class CacheClosedError(CacheError):
    """Raised when an operation is attempted on a closed cache."""


class CacheKind(StrEnum):
    """Which flavour of external call a cache key belongs to."""

    JUDGE = "judge"
    EMBEDDING = "embedding"


def normalize_text(text: str) -> str:
    """Normalise unicode and whitespace so cosmetic edits share one cache key."""
    unified = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [" ".join(line.split()) for line in unified.split("\n")]
    return "\n".join(lines).strip()


def make_cache_key(*, kind: CacheKind, request: str, model: str, rubric_version: str) -> str:
    """Return the SHA-256 hex digest identifying one external call."""
    material = _FIELD_SEPARATOR.join(
        (str(kind), normalize_text(request), model.strip(), rubric_version.strip())
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _pack_vector(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}d", *vector)


def _unpack_vector(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 8}d", blob))


class SqliteCache:
    """SQLite-backed store for judge payloads and embedding vectors."""

    def __init__(
        self, db_path: Path | str, *, busy_timeout_seconds: float = DEFAULT_BUSY_TIMEOUT_SECONDS
    ) -> None:
        self.db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None
        if self.db_path.is_dir():
            raise CacheError(f"Cache path is a directory, not a database: {self.db_path}")
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                str(self.db_path), timeout=busy_timeout_seconds, isolation_level=None
            )
        except (OSError, sqlite3.Error) as exc:
            raise CacheError(f"Cannot open cache database {self.db_path}: {exc}") from exc
        self._connection = connection
        try:
            self._prepare(connection)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _prepare(connection: sqlite3.Connection) -> None:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            row = connection.execute("PRAGMA user_version").fetchone()
            version = 0 if row is None else int(row[0])
            if version not in (0, SCHEMA_VERSION):
                raise CacheError(
                    f"Unsupported cache schema version {version}; expected {SCHEMA_VERSION}."
                )
            connection.executescript(_SCHEMA)
            if version != SCHEMA_VERSION:
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except sqlite3.Error as exc:
            raise CacheError(f"Cannot initialise cache schema: {exc}") from exc

    def get_judge_response(self, cache_key: str) -> JudgeResponsePayload | None:
        """Return the cached judge payload for ``cache_key``, or ``None`` on a miss."""
        row = self._fetch_one(_SELECT_JUDGE, cache_key)
        if row is None:
            return None
        payload_json = row[0]
        if not isinstance(payload_json, str):
            logger.warning("Discarding non-text judge cache row: %s", cache_key)
            return None
        try:
            return JudgeResponsePayload.model_validate_json(payload_json)
        except ValidationError:
            logger.warning("Discarding corrupt judge cache row: %s", cache_key)
            return None

    def get_embedding(self, cache_key: str) -> list[float] | None:
        """Return the cached embedding for ``cache_key``, or ``None`` on a miss."""
        row = self._fetch_one(_SELECT_EMBEDDING, cache_key)
        if row is None:
            return None
        blob = row[0]
        if not isinstance(blob, bytes) or not blob or len(blob) % 8:
            logger.warning("Discarding corrupt embedding cache row: %s", cache_key)
            return None
        return _unpack_vector(blob)

    def put_judge_response(
        self,
        cache_key: str,
        payload: JudgeResponsePayload,
        *,
        model: str,
        rubric_version: str,
    ) -> None:
        """Persist a validated judge payload, overwriting any existing row."""
        params = (cache_key, model, rubric_version, payload.model_dump_json(), time.time())
        self._write(_UPSERT_JUDGE, params)

    def put_embedding(
        self,
        cache_key: str,
        vector: Sequence[float],
        *,
        model: str,
        rubric_version: str,
    ) -> None:
        """Persist an embedding vector; rejects empty or non-finite input."""
        values = [float(value) for value in vector]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding must be a non-empty sequence of finite floats.")
        params = (cache_key, model, rubric_version, _pack_vector(values), time.time())
        self._write(_UPSERT_EMBEDDING, params)

    def clear(self) -> int:
        """Delete every cached row and return how many rows were removed."""
        connection = self._connection_or_raise()
        removed = 0
        try:
            for table in _TABLES:
                row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                removed += 0 if row is None else int(row[0])
            for table in _TABLES:
                connection.execute(f"DELETE FROM {table}")
        except sqlite3.Error as exc:
            raise CacheError(f"Failed to clear cache: {exc}") from exc
        return removed

    def close(self) -> None:
        """Close the underlying connection; safe to call more than once."""
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def __enter__(self) -> SqliteCache:
        self._connection_or_raise()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _connection_or_raise(self) -> sqlite3.Connection:
        if self._connection is None:
            raise CacheClosedError(f"Cache at {self.db_path} is closed.")
        return self._connection

    def _fetch_one(self, sql: str, cache_key: str) -> tuple[object, ...] | None:
        connection = self._connection_or_raise()
        try:
            row = connection.execute(sql, (cache_key,)).fetchone()
        except sqlite3.Error as exc:
            raise CacheError(f"Cache read failed: {exc}") from exc
        return None if row is None else tuple(row)

    def _write(self, sql: str, params: tuple[object, ...]) -> None:
        connection = self._connection_or_raise()
        try:
            connection.execute(sql, params)
        except sqlite3.Error as exc:
            raise CacheError(f"Cache write failed: {exc}") from exc
