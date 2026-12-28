"""Connection defaults, PRAGMAs and the write-transaction context manager."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from yap.core.db.connection import (
    DB_ENV_VAR,
    DEFAULT_DB_PATH,
    MIN_SQLITE_VERSION,
    connect,
    connect_readonly,
    db_path,
    require_sqlite,
    transaction,
)


def test_db_path_prefers_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "env.db"))

    assert db_path(tmp_path / "configured.db") == tmp_path / "env.db"


def test_db_path_falls_back_to_the_configured_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DB_ENV_VAR, raising=False)

    assert db_path(tmp_path / "configured.db") == tmp_path / "configured.db"


def test_db_path_defaults_next_to_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DB_ENV_VAR, raising=False)

    assert db_path() == DEFAULT_DB_PATH
    assert DEFAULT_DB_PATH.name == "yap.db"


def test_connect_sets_the_required_pragmas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "pragmas.db"))
    conn = connect()
    try:
        assert conn.row_factory is sqlite3.Row
        assert conn.isolation_level is None
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    finally:
        conn.close()


def test_connect_creates_missing_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "yap.db"

    conn = connect(target)
    try:
        conn.execute("CREATE TABLE t (a INTEGER)")
    finally:
        conn.close()

    assert target.exists()


def test_connect_readonly_refuses_writes(tmp_path: Path) -> None:
    target = tmp_path / "ro.db"
    writer = connect(target)
    try:
        writer.execute("CREATE TABLE t (a INTEGER)")
        writer.execute("INSERT INTO t VALUES (1)")
    finally:
        writer.close()

    reader = connect_readonly(target)
    try:
        assert reader.execute("SELECT a FROM t").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            reader.execute("INSERT INTO t VALUES (2)")
    finally:
        reader.close()


def test_connect_readonly_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        connect_readonly(tmp_path / "nope.db")


def test_transaction_commits_on_success(tmp_path: Path) -> None:
    conn = connect(tmp_path / "commit.db")
    try:
        conn.execute("CREATE TABLE t (a INTEGER)")
        with transaction(conn) as active:
            active.execute("INSERT INTO t VALUES (1)")
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
        assert not conn.in_transaction
    finally:
        conn.close()


def test_transaction_rolls_back_and_reraises(tmp_path: Path) -> None:
    conn = connect(tmp_path / "rollback.db")
    try:
        conn.execute("CREATE TABLE t (a INTEGER)")
        with pytest.raises(ValueError, match="boom"):
            with transaction(conn) as active:
                active.execute("INSERT INTO t VALUES (1)")
                raise ValueError("boom")

        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
        # The rollback left no lock behind: a second transaction still works.
        with transaction(conn) as active:
            active.execute("INSERT INTO t VALUES (2)")
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    finally:
        conn.close()


def test_transaction_rolls_back_when_the_commit_itself_fails(tmp_path: Path) -> None:
    conn = connect(tmp_path / "deferred.db")
    try:
        conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE child ("
            "  a INTEGER,"
            "  parent_id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED"
            ")"
        )

        # A deferred foreign key is only checked at COMMIT, so this fails on the
        # way out of the block rather than on the INSERT.
        with pytest.raises(sqlite3.IntegrityError):
            with transaction(conn) as active:
                active.execute("INSERT INTO child VALUES (1, 404)")

        assert not conn.in_transaction
        assert conn.execute("SELECT COUNT(*) FROM child").fetchone()[0] == 0
        # The failed commit left no lock behind: a later transaction still works.
        conn.execute("INSERT INTO parent VALUES (1)")
        with transaction(conn) as active:
            active.execute("INSERT INTO child VALUES (2, 1)")
        assert conn.execute("SELECT COUNT(*) FROM child").fetchone()[0] == 1
    finally:
        conn.close()


def test_require_sqlite_accepts_the_running_version(tmp_path: Path) -> None:
    conn = connect(tmp_path / "version.db")
    try:
        require_sqlite(conn)
        assert MIN_SQLITE_VERSION == (3, 38, 0)
        assert sqlite3.sqlite_version_info >= MIN_SQLITE_VERSION
        assert conn.execute("SELECT json_valid('{}')").fetchone()[0] == 1
    finally:
        conn.close()


def test_require_sqlite_rejects_an_old_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 0))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.37.0")
    conn = connect(tmp_path / "old.db")
    try:
        with pytest.raises(RuntimeError, match="3.38.0 or newer"):
            require_sqlite(conn)
    finally:
        conn.close()


def test_a_read_only_open_of_a_path_with_uri_characters(tmp_path: Path) -> None:
    folder = tmp_path / "a#b?c%20"
    folder.mkdir()
    connect(folder / "yap.db").close()

    with closing(connect_readonly(folder / "yap.db")) as conn:
        assert conn.execute("PRAGMA database_list").fetchone()[2].endswith("yap.db")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE t (x)")

    assert list(tmp_path.iterdir()) == [folder]
