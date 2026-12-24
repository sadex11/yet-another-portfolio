"""The ``download_runs`` journal: statement downloads started from the app.

A run moves ``running`` -> ``downloaded`` | ``login_required`` | ``failed``,
and a ``downloaded`` run becomes ``imported`` once the user confirms the import.
The file is fetched by a headless browser run and only *previewed* here; the
live import is always a separate, explicit step.

Timestamps come from SQLite (``datetime('now')``, UTC), as in ``sync_runs``.
Every write is a single statement on an autocommit connection.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from yap.core import connectors

#: The statuses the schema's CHECK constraint accepts.
STATUSES: tuple[str, ...] = (
    "running",
    "downloaded",
    "login_required",
    "failed",
    "imported",
)

#: The outcomes :func:`finish` may record. ``imported`` is set only by
#: :func:`mark_imported`, and ``running`` is what :func:`start` writes.
FINISHED_STATUSES: tuple[str, ...] = ("downloaded", "login_required", "failed")

#: A ``running`` row older than this is a run that died without closing its
#: row (a killed process, a reboot). It no longer blocks a new download.
STALE_AFTER_MINUTES = 20

_COLUMNS = (
    "id, source, started_at, finished_at, status, date_from, date_to, "
    "file_path, preview, error"
)


@dataclass(frozen=True)
class DownloadRun:
    """One row of the journal. ``preview`` is the dry-run import's counts."""

    id: int
    source: str
    started_at: str
    finished_at: str | None
    status: str
    date_from: str | None
    date_to: str | None
    file_path: str | None
    preview: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None


def _check_source(source: str) -> None:
    known = tuple(connectors.downloads())
    if source not in known:
        raise ValueError(
            f"Unknown download source {source!r}; expected one of {', '.join(known)}"
        )


def _row(raw: tuple[Any, ...]) -> DownloadRun:
    return DownloadRun(
        id=int(raw[0]),
        source=str(raw[1]),
        started_at=str(raw[2]),
        finished_at=raw[3],
        status=str(raw[4]),
        date_from=raw[5],
        date_to=raw[6],
        file_path=raw[7],
        preview=json.loads(raw[8] or "{}"),
        error=raw[9],
    )


def start(conn: sqlite3.Connection, source: str, date_from: str, date_to: str) -> int:
    """Open a ``running`` row for ``source`` and return its id."""
    _check_source(source)
    cursor = conn.execute(
        "INSERT INTO download_runs (source, status, date_from, date_to) "
        "VALUES (?, 'running', ?, ?)",
        (source, date_from, date_to),
    )
    return int(cursor.lastrowid or 0)


def finish(
    conn: sqlite3.Connection,
    run_id: int,
    status: str,
    *,
    file_path: str | None = None,
    preview: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """Close the run with its outcome; an unknown run or status raises."""
    if status not in FINISHED_STATUSES:
        raise ValueError(
            f"Cannot finish a download as {status!r}; "
            f"expected one of {', '.join(FINISHED_STATUSES)}"
        )
    cursor = conn.execute(
        "UPDATE download_runs SET status = ?, file_path = ?, preview = ?, "
        "error = ?, finished_at = datetime('now') WHERE id = ?",
        (status, file_path, json.dumps(dict(preview or {})), error, run_id),
    )
    if cursor.rowcount == 0:
        raise LookupError(f"No download run with id {run_id}")


def mark_imported(
    conn: sqlite3.Connection, run_id: int, report: Mapping[str, Any]
) -> None:
    """Record that a ``downloaded`` run's file went into the ledger.

    The import's own counts are merged into ``preview`` under ``imported``, so
    the row keeps both what the dry run predicted and what actually landed.
    """
    current = get(conn, run_id)
    if current is None:
        raise LookupError(f"No download run with id {run_id}")
    if current.status != "downloaded":
        raise ValueError(
            f"Download run {run_id} is {current.status!r}, not 'downloaded'"
        )
    preview = {**current.preview, "imported": dict(report)}
    conn.execute(
        "UPDATE download_runs SET status = 'imported', preview = ? WHERE id = ?",
        (json.dumps(preview), run_id),
    )


def get(conn: sqlite3.Connection, run_id: int) -> DownloadRun | None:
    """Return one run by id, or ``None``."""
    raw = conn.execute(
        f"SELECT {_COLUMNS} FROM download_runs WHERE id = ?", (run_id,)
    ).fetchone()
    return None if raw is None else _row(raw)


def latest(conn: sqlite3.Connection, source: str) -> DownloadRun | None:
    """Return the newest run for ``source``, whatever its status."""
    _check_source(source)
    raw = conn.execute(
        f"SELECT {_COLUMNS} FROM download_runs WHERE source = ? "
        "ORDER BY id DESC LIMIT 1",
        (source,),
    ).fetchone()
    return None if raw is None else _row(raw)


def last_downloaded_at(conn: sqlite3.Connection, source: str) -> str | None:
    """When ``source`` last produced a file (``downloaded`` or ``imported``)."""
    _check_source(source)
    row = conn.execute(
        "SELECT MAX(finished_at) FROM download_runs "
        "WHERE source = ? AND status IN ('downloaded', 'imported')",
        (source,),
    ).fetchone()
    return None if row is None else row[0]


def is_running(conn: sqlite3.Connection, source: str) -> bool:
    """Whether a live (not stale) ``running`` row exists for ``source``."""
    _check_source(source)
    row = conn.execute(
        "SELECT 1 FROM download_runs WHERE source = ? AND status = 'running' "
        "AND started_at >= datetime('now', ?) LIMIT 1",
        (source, f"-{STALE_AFTER_MINUTES} minutes"),
    ).fetchone()
    return row is not None


def running_source(conn: sqlite3.Connection) -> str | None:
    """The source of any live (not stale) ``running`` row, or ``None``."""
    row = conn.execute(
        "SELECT source FROM download_runs WHERE status = 'running' "
        "AND started_at >= datetime('now', ?) ORDER BY id DESC LIMIT 1",
        (f"-{STALE_AFTER_MINUTES} minutes",),
    ).fetchone()
    return None if row is None else str(row[0])


def fail_stale(conn: sqlite3.Connection) -> int:
    """Close ``running`` rows nobody will ever finish; return how many."""
    cursor = conn.execute(
        "UPDATE download_runs SET status = 'failed', finished_at = datetime('now'), "
        "error = 'run never finished' "
        "WHERE status = 'running' AND started_at < datetime('now', ?)",
        (f"-{STALE_AFTER_MINUTES} minutes",),
    )
    return int(cursor.rowcount)
