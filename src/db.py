"""SQLite connection and small query helpers."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from . import config

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
_conn_path: Path | None = None


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Return the shared connection, opening it (or switching DB file) if needed."""
    global _conn, _conn_path
    with _lock:
        if path is None and _conn is not None:
            return _conn  # keep whatever database use_database() selected
        target = Path(path) if path else config.DB_PATH
        if _conn is None or _conn_path != target:
            if _conn is not None:
                _conn.close()
            _conn = sqlite3.connect(target, check_same_thread=False, isolation_level=None)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.execute("PRAGMA foreign_keys=ON")
            _conn_path = target
        return _conn


def close() -> None:
    """Close the shared connection (Windows can't delete or rebuild a DB file that is still open)."""
    global _conn, _conn_path
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn, _conn_path = None, None


def current_path() -> Path | None:
    return _conn_path


def use_database(path: str | Path) -> None:
    """Point the whole app at a different DB file (used by tests)."""
    connect(path)


def query(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with _lock:
        cur = connect().execute(sql, tuple(params))
        return [dict(r) for r in cur.fetchall()]


def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    """Run a write statement; returns lastrowid."""
    with _lock:
        cur = connect().execute(sql, tuple(params))
        return cur.lastrowid


class transaction:
    """`with db.transaction():` groups several writes atomically."""

    def __enter__(self):
        _lock.acquire()
        connect().execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            connect().execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            _lock.release()
        return False
