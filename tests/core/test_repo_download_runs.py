"""The download journal: app-started statement downloads and their outcome."""

import sqlite3

import pytest

from yap.core.repositories import download_runs


def test_start_opens_a_running_row(conn: sqlite3.Connection) -> None:
    run_id = download_runs.start(conn, "broker_x", "2026-10-10", "2026-11-10")

    run = download_runs.get(conn, run_id)
    assert run is not None
    assert (run.source, run.status, run.finished_at) == ("broker_x", "running", None)
    assert (run.date_from, run.date_to) == ("2026-10-10", "2026-11-10")
    assert download_runs.is_running(conn, "broker_x")
    assert not download_runs.is_running(conn, "lender_b")


def test_unknown_source_is_rejected(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="revolut"):
        download_runs.start(conn, "revolut", "2026-10-10", "2026-11-10")


def test_finish_records_file_and_preview(conn: sqlite3.Connection) -> None:
    run_id = download_runs.start(conn, "lender_a", "2026-10-11", "2026-11-10")

    download_runs.finish(
        conn, run_id, "downloaded", file_path="/x/p.xlsx", preview={"new": 3}
    )

    run = download_runs.get(conn, run_id)
    assert run is not None
    assert run.status == "downloaded"
    assert run.file_path == "/x/p.xlsx"
    assert run.preview == {"new": 3}
    assert run.finished_at is not None
    assert download_runs.last_downloaded_at(conn, "lender_a") == run.finished_at
    assert not download_runs.is_running(conn, "lender_a")


@pytest.mark.parametrize("status", ["running", "imported", "success"])
def test_finish_rejects_non_terminal_statuses(
    conn: sqlite3.Connection, status: str
) -> None:
    run_id = download_runs.start(conn, "broker_x", "2026-10-10", "2026-11-10")

    with pytest.raises(ValueError):
        download_runs.finish(conn, run_id, status)


def test_finish_unknown_run_raises(conn: sqlite3.Connection) -> None:
    with pytest.raises(LookupError):
        download_runs.finish(conn, 999, "failed")


def test_failed_and_login_runs_do_not_count_as_downloads(
    conn: sqlite3.Connection,
) -> None:
    first = download_runs.start(conn, "lender_b", "2026-10-10", "2026-11-10")
    download_runs.finish(conn, first, "login_required", error="logged out")
    second = download_runs.start(conn, "lender_b", "2026-10-10", "2026-11-10")
    download_runs.finish(conn, second, "failed", error="boom")

    assert download_runs.last_downloaded_at(conn, "lender_b") is None
    latest = download_runs.latest(conn, "lender_b")
    assert latest is not None and latest.id == second


def test_mark_imported_keeps_the_preview(conn: sqlite3.Connection) -> None:
    run_id = download_runs.start(conn, "broker_x", "2026-10-10", "2026-11-10")
    download_runs.finish(
        conn, run_id, "downloaded", file_path="/x", preview={"new": 10}
    )

    download_runs.mark_imported(conn, run_id, {"inserted": 10})

    run = download_runs.get(conn, run_id)
    assert run is not None
    assert run.status == "imported"
    assert run.preview == {"new": 10, "imported": {"inserted": 10}}
    # An imported run still is the last download.
    assert download_runs.last_downloaded_at(conn, "broker_x") == run.finished_at


def test_mark_imported_refuses_a_run_that_is_not_downloaded(
    conn: sqlite3.Connection,
) -> None:
    run_id = download_runs.start(conn, "broker_x", "2026-10-10", "2026-11-10")

    with pytest.raises(ValueError, match="running"):
        download_runs.mark_imported(conn, run_id, {})


def test_stale_running_rows_are_failed(conn: sqlite3.Connection) -> None:
    run_id = download_runs.start(conn, "broker_x", "2026-10-10", "2026-11-10")
    conn.execute(
        "UPDATE download_runs SET started_at = datetime('now', '-1 hour') WHERE id = ?",
        (run_id,),
    )

    assert not download_runs.is_running(conn, "broker_x")
    assert download_runs.fail_stale(conn) == 1
    run = download_runs.get(conn, run_id)
    assert run is not None and run.status == "failed"
