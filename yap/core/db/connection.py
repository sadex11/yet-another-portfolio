"""Opening the database the same way from every entry point.

Cron writes while Streamlit reads, so every connection runs in WAL mode with a
busy timeout, foreign keys on and autocommit (``isolation_level=None``) so that
:func:`transaction` can issue an explicit ``BEGIN IMMEDIATE``.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: Overrides every other source of the database location.
DB_ENV_VAR = "YAP_DB"

#: ``yap/core/db/connection.py`` -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "yap.db"

#: ``json_valid()`` in a CHECK constraint needs SQLite 3.38.
MIN_SQLITE_VERSION: tuple[int, int, int] = (3, 38, 0)

_PRAGMAS: tuple[str, ...] = (
    "PRAGMA foreign_keys=ON",
    "PRAGMA journal_mode=WAL",
    "PRAGMA busy_timeout=5000",
)


def db_path(configured: str | Path | None = None) -> Path:
    """Return the database file: env var, then ``configured``, then the default."""
    from_env = os.environ.get(DB_ENV_VAR)
    if from_env:
        return Path(from_env).expanduser()
    if configured is not None:
        return Path(configured).expanduser()
    return DEFAULT_DB_PATH


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a read-write connection with the project-wide PRAGMAs applied."""
    target = Path(path).expanduser() if path is not None else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    make_private(target)
    conn = sqlite3.connect(target, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        for pragma in _PRAGMAS:
            conn.execute(pragma)
    except BaseException:
        # Either return a fully configured connection or leave nothing open.
        conn.close()
        raise
    return conn


def make_private(path: Path) -> None:
    """Create ``path`` empty, or tighten it, so only its owner can read it.

    SQLite gives the ``-wal`` and ``-shm`` files the database's own mode.
    """
    # Someone else's file cannot be changed; opening it still works as before.
    with contextlib.suppress(OSError):
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        return
    with contextlib.suppress(OSError):
        if path.is_file() and path.stat().st_mode & 0o077:
            path.chmod(0o600)


def private_dir(path: Path) -> None:
    """Make ``path`` a directory only its owner can enter."""
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.chmod(0o700)


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """Open an existing database read-only (used for the legacy migration)."""
    target = Path(path).expanduser().resolve()
    conn = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run a write transaction: ``BEGIN IMMEDIATE`` then commit, or roll back.

    The ``COMMIT`` is inside the ``try`` on purpose: a commit can fail on its own
    (disk full, ``SQLITE_BUSY``, a deferred foreign key checked at commit time),
    and that must roll back like any other failure rather than leave the
    transaction — and its write lock — open on the connection.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        # Never let a failing rollback hide why the body failed.
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise


def require_sqlite(conn: sqlite3.Connection) -> None:
    """Fail clearly when the runtime SQLite cannot run the schema."""
    if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
        wanted = ".".join(str(part) for part in MIN_SQLITE_VERSION)
        raise RuntimeError(
            f"SQLite {wanted} or newer is required for json_valid() CHECK "
            f"constraints; this interpreter links {sqlite3.sqlite_version}"
        )
    conn.execute("SELECT json_valid('{}')")
