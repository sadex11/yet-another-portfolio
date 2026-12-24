"""The sync journal: one row per job run, and the per-job summary."""

import sqlite3

import pytest

from yap.core.repositories import sync_runs


def test_start_records_a_running_row(conn: sqlite3.Connection) -> None:
    run_id = sync_runs.start(conn, "fx")

    row = conn.execute(
        "SELECT job, status, finished_at, rows_written FROM sync_runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    assert row["job"] == "fx"
    assert row["status"] == "running"
    assert row["finished_at"] is None
    assert row["rows_written"] == 0


def test_finish_stamps_the_outcome(conn: sqlite3.Connection) -> None:
    run_id = sync_runs.start(conn, "prices")

    sync_runs.finish(conn, run_id, "success", rows_written=27, details={"assets": 12})

    row = conn.execute("SELECT * FROM sync_runs WHERE id = ?", (run_id,)).fetchone()
    assert row["status"] == "success"
    assert row["rows_written"] == 27
    assert row["finished_at"] is not None
    assert row["details"] == '{"assets": 12}'


def test_finish_rejects_an_unknown_status(conn: sqlite3.Connection) -> None:
    run_id = sync_runs.start(conn, "prices")

    with pytest.raises(ValueError, match="partial"):
        sync_runs.finish(conn, run_id, "partial")


def test_finish_rejects_an_unknown_run(conn: sqlite3.Connection) -> None:
    with pytest.raises(LookupError, match="999"):
        sync_runs.finish(conn, 999, "success")


def test_every_declared_status_is_accepted_by_the_database(
    conn: sqlite3.Connection,
) -> None:
    """``STATUSES`` restates the schema's CHECK; the two must not drift apart."""
    for status in sync_runs.STATUSES:
        run_id = sync_runs.start(conn, "fx")
        sync_runs.finish(conn, run_id, status)

    stored = [
        row[0] for row in conn.execute("SELECT status FROM sync_runs ORDER BY id")
    ]
    assert stored == list(sync_runs.STATUSES)


def test_last_runs_summarises_each_job(conn: sqlite3.Connection) -> None:
    ok = sync_runs.start(conn, "fx")
    sync_runs.finish(conn, ok, "success", rows_written=5)

    first_prices = sync_runs.start(conn, "prices")
    sync_runs.finish(conn, first_prices, "success", rows_written=100)
    broken = sync_runs.start(conn, "prices")
    sync_runs.finish(conn, broken, "failed", details={"error": "justetf 503"})

    skipped = sync_runs.start(conn, "ibkr")
    sync_runs.finish(conn, skipped, "skipped")

    summary = sync_runs.last_runs(conn).set_index("job")

    assert list(summary.columns) == [
        column for column in sync_runs.LAST_RUN_COLUMNS if column != "job"
    ]
    assert list(summary.index) == ["fx", "ibkr", "prices"]
    assert summary.loc["prices", "status"] == "failed"
    assert summary.loc["prices", "last_error"] == '{"error": "justetf 503"}'
    assert summary.loc["prices", "last_success_at"] is not None
    assert summary.loc["fx", "rows_written"] == 5
    assert summary.loc["ibkr", "status"] == "skipped"
    assert summary.loc["ibkr", "last_error"] is None


def test_last_runs_on_an_empty_journal_still_has_the_columns(
    conn: sqlite3.Connection,
) -> None:
    frame = sync_runs.last_runs(conn)

    assert frame.empty
    assert list(frame.columns) == list(sync_runs.LAST_RUN_COLUMNS)


def test_a_still_running_job_is_reported_as_running(
    conn: sqlite3.Connection,
) -> None:
    done = sync_runs.start(conn, "fund_house")
    sync_runs.finish(conn, done, "success")
    sync_runs.start(conn, "fund_house")

    summary = sync_runs.last_runs(conn).set_index("job")

    assert summary.loc["fund_house", "status"] == "running"
    assert summary.loc["fund_house", "finished_at"] is None
    assert summary.loc["fund_house", "last_success_at"] is not None


def test_succeeded_since_looks_only_at_successes_of_that_job(
    conn: sqlite3.Connection,
) -> None:
    conn.execute(
        "INSERT INTO sync_runs (job, started_at, finished_at, status) "
        "VALUES ('prices', '2026-09-11 18:00:00', '2026-09-11 18:05:00', 'success')"
    )

    assert sync_runs.succeeded_since(conn, "prices", "2026-09-11") is True
    assert sync_runs.succeeded_since(conn, "prices", "2026-09-11 18:05:00") is True
    assert sync_runs.succeeded_since(conn, "prices", "2026-09-12") is False
    assert sync_runs.succeeded_since(conn, "fx", "2026-09-11") is False


def test_succeeded_since_ignores_a_run_that_did_not_succeed(
    conn: sqlite3.Connection,
) -> None:
    for status in ("failed", "skipped"):
        conn.execute(
            "INSERT INTO sync_runs (job, started_at, finished_at, status) "
            "VALUES (?, '2026-09-14 09:00:00', '2026-09-14 09:01:00', ?)",
            (sync_runs.PRICES_JOB, status),
        )
    sync_runs.start(conn, sync_runs.PRICES_JOB)

    assert sync_runs.succeeded_since(conn, sync_runs.PRICES_JOB, "2026-09-14") is False


def test_succeeded_since_on_an_empty_journal_is_false(
    conn: sqlite3.Connection,
) -> None:
    assert sync_runs.succeeded_since(conn, sync_runs.PRICES_JOB, "2000-01-01") is False


def test_max_id_is_zero_until_a_job_has_run(conn: sqlite3.Connection) -> None:
    assert sync_runs.max_id(conn) == 0

    run_id = sync_runs.start(conn, "prices")

    assert sync_runs.max_id(conn) == run_id
