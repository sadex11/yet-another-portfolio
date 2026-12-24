"""The ``sync_runs`` journal: what ran, when, and how it ended.

This replaces the old once-a-day ``import_log`` gate. Nothing reads these rows
to decide whether to run -- coverage does that -- so a failed run simply retries
next time, and the UI can show the last outcome per job.

Timestamps are written by SQLite (``datetime('now')``, UTC), exactly like the
``started_at`` default in the schema, so both ends of a run are stamped by the
same clock in the same format.

Every write here is a single statement on an autocommit connection, so no
explicit transaction is needed: a run is opened and closed independently of
whatever the job itself writes, and stays recorded even when that work fails.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Any

import pandas as pd

#: The statuses the schema's CHECK constraint accepts.
STATUSES: tuple[str, ...] = ("running", "success", "failed", "skipped")

#: The job that refreshes daily closes, and the one a reader's freshness check
#: asks about. Named here because the journal is what records it.
PRICES_JOB = "prices"

LAST_RUN_COLUMNS: tuple[str, ...] = (
    "job",
    "status",
    "started_at",
    "finished_at",
    "rows_written",
    "last_success_at",
    "last_error",
)

# The last run, the last success and the last failure of a job are three
# different rows, so they are three separate lookups joined back on the job:
# a job whose latest run failed still reports when it last succeeded.
_LAST_RUNS_SQL = """
    WITH ranked AS (
        SELECT job, status, started_at, finished_at, rows_written,
               ROW_NUMBER() OVER (PARTITION BY job ORDER BY id DESC) AS rn
        FROM sync_runs
    ),
    succeeded AS (
        SELECT job, MAX(finished_at) AS last_success_at
        FROM sync_runs WHERE status = 'success' GROUP BY job
    ),
    failed AS (
        SELECT job, details AS last_error FROM (
            SELECT job, details,
                   ROW_NUMBER() OVER (PARTITION BY job ORDER BY id DESC) AS rn
            FROM sync_runs WHERE status = 'failed'
        ) WHERE rn = 1
    )
    SELECT ranked.job, ranked.status, ranked.started_at, ranked.finished_at,
           ranked.rows_written, succeeded.last_success_at, failed.last_error
    FROM ranked
    LEFT JOIN succeeded ON succeeded.job = ranked.job
    LEFT JOIN failed ON failed.job = ranked.job
    WHERE ranked.rn = 1
    ORDER BY ranked.job
"""


def start(conn: sqlite3.Connection, job: str) -> int:
    """Open a ``running`` row for ``job`` and return its id."""
    cursor = conn.execute(
        "INSERT INTO sync_runs (job, status) VALUES (?, 'running')", (job,)
    )
    return int(cursor.lastrowid or 0)


def finish(
    conn: sqlite3.Connection,
    run_id: int,
    status: str,
    rows_written: int = 0,
    details: Mapping[str, Any] | None = None,
) -> None:
    """Close the run with its outcome.

    ``details`` is stored as JSON (an omitted one as ``{}``), so a failed run
    can carry its error and a successful one whatever it counted. An unknown
    ``status`` raises before the write, and closing a run that does not exist
    raises rather than silently doing nothing.
    """
    if status not in STATUSES:
        raise ValueError(
            f"Unknown sync status {status!r}; expected one of {', '.join(STATUSES)}"
        )
    cursor = conn.execute(
        "UPDATE sync_runs SET status = ?, rows_written = ?, details = ?, "
        "finished_at = datetime('now') WHERE id = ?",
        (status, int(rows_written), json.dumps(dict(details or {})), run_id),
    )
    if cursor.rowcount == 0:
        raise LookupError(f"No sync run with id {run_id}")


def succeeded_since(conn: sqlite3.Connection, job: str, since: str) -> bool:
    """Return whether ``job`` has a successful run that finished at or after ``since``.

    ``since`` is compared against ``finished_at``, which is
    ``"YYYY-MM-DD HH:MM:SS"``: a bare ``"YYYY-MM-DD"`` therefore keeps every
    run that finished on that day or later, which is how a caller asks "has
    this job succeeded since Friday?".

    Only ``success`` counts. A run that failed, was skipped or is still going
    proves the job is alive, not that the data behind it arrived.
    """
    row = conn.execute(
        "SELECT 1 FROM sync_runs "
        "WHERE job = ? AND status = 'success' AND finished_at >= ? LIMIT 1",
        (job, since),
    ).fetchone()
    return row is not None


def max_id(conn: sqlite3.Connection) -> int:
    """Return the newest run id, or ``0`` when nothing has ever run."""
    return int(conn.execute("SELECT MAX(id) FROM sync_runs").fetchone()[0] or 0)


def last_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return one row per job: its last run, last success and last error.

    Jobs are ordered by name. A job still running reports ``running`` with no
    ``finished_at``, and ``last_error`` is ``None`` until a run of that job
    has failed.
    """
    # An empty journal still carries LAST_RUN_COLUMNS: pandas takes the names
    # from the cursor description, not from the rows. Selecting them again
    # pins the published column order to this module, not to the query.
    frame = pd.read_sql_query(_LAST_RUNS_SQL, conn)
    return frame[list(LAST_RUN_COLUMNS)]
