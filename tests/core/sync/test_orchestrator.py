"""Phases, timeouts, exception guards, sync_runs rows and exit codes."""

import asyncio
import json
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from yap.core.config import ConfigError
from yap.core.db.connection import connect
from yap.core.models import JobResult
from yap.core.sync.context import SyncContext
from yap.core.sync.orchestrator import (
    all_jobs,
    JobFactory,
    exit_code,
    expand_job_names,
    failed,
    run_phase,
    run_sync,
)

#: A message shaped like the ones an HTTP client raises: the secret is in the
#: query string, which is exactly what must never reach the journal or the log.
LEAKY_MESSAGE = "GET https://flex.example/api?token=SUPERSECRET&q=1 failed"


class FakeJob:
    def __init__(
        self,
        name: str,
        *,
        result: JobResult | None = None,
        raises: BaseException | None = None,
        hangs: bool = False,
        sleeps: float = 0.0,
    ) -> None:
        self.name = name
        self._result = result or JobResult(job=name, status="success", rows_written=1)
        self._raises = raises
        self._hangs = hangs
        self._sleeps = sleeps
        self.started_at: float | None = None

    async def run(self, ctx: SyncContext) -> JobResult:
        self.started_at = asyncio.get_running_loop().time()
        if self._hangs:
            await asyncio.sleep(60)
        if self._sleeps:
            await asyncio.sleep(self._sleeps)
        if self._raises is not None:
            raise self._raises
        return self._result


def factories_for(*jobs: FakeJob) -> dict[str, JobFactory]:
    """A registry that hands out the prepared fakes, so nothing real is built."""

    def hand_out(prepared: FakeJob) -> JobFactory:
        def factory(_ctx: SyncContext) -> FakeJob:
            return prepared

        return factory

    return {job.name: hand_out(job) for job in jobs}


def test_expand_job_names_handles_all_and_rejects_unknown() -> None:
    assert expand_job_names(["all"]) == all_jobs()
    assert expand_job_names(["fx", "prices"]) == ("fx", "prices")
    assert expand_job_names(["prices", "fx", "prices"]) == (
        "prices",
        "fx",
    ), "order kept, deduped"
    with pytest.raises(ValueError, match="unknown job"):
        expand_job_names(["nope"])


def test_run_phase_runs_jobs_concurrently_and_returns_their_results(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    jobs = [FakeJob("fx"), FakeJob("prices")]

    results = asyncio.run(run_phase(jobs, ctx))

    assert [r.job for r in results] == ["fx", "prices"]
    assert all(r.status == "success" for r in results)


def test_a_raising_job_becomes_a_failed_result_not_an_exception(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()

    results = asyncio.run(run_phase([FakeJob("fx", raises=RuntimeError("boom"))], ctx))

    assert results[0].status == "failed"
    assert "RuntimeError: boom" in results[0].details["error"]


def test_one_failing_job_does_not_cancel_its_siblings(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    jobs = [
        FakeJob("fx", raises=RuntimeError("boom")),
        FakeJob("prices", sleeps=0.02),
    ]

    results = asyncio.run(run_phase(jobs, ctx))

    assert [(r.job, r.status) for r in results] == [
        ("fx", "failed"),
        ("prices", "success"),
    ]


def test_a_hanging_job_is_timed_out(make_ctx: Callable[..., SyncContext]) -> None:
    ctx = make_ctx(sync_overrides={"job_timeout_seconds": 0.05})

    results = asyncio.run(run_phase([FakeJob("fund_house", hangs=True)], ctx))

    assert results[0].status == "failed"
    assert "timeout" in results[0].details["error"]
    assert results[0].details["error_kind"] == "timeout"


def test_every_job_writes_a_sync_runs_row_whatever_happens(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx()

    asyncio.run(
        run_phase([FakeJob("fx"), FakeJob("prices", raises=ValueError("x"))], ctx)
    )

    rows = conn.execute("SELECT job, status FROM sync_runs ORDER BY job").fetchall()
    assert [(r["job"], r["status"]) for r in rows] == [
        ("fx", "success"),
        ("prices", "failed"),
    ]


def test_the_sync_runs_row_carries_the_counts_and_the_duration(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx()
    job = FakeJob("fx", result=JobResult(job="fx", status="success", rows_written=7))

    asyncio.run(run_phase([job], ctx))

    row = conn.execute(
        "SELECT rows_written, details, finished_at FROM sync_runs"
    ).fetchone()
    assert row["rows_written"] == 7
    assert row["finished_at"] is not None
    assert json.loads(row["details"])["duration_s"] >= 0


def test_a_dry_run_writes_no_sync_runs_row_at_all(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx(dry_run=True)

    results = asyncio.run(
        run_phase([FakeJob("fx"), FakeJob("prices", raises=ValueError("x"))], ctx)
    )

    assert [r.status for r in results] == ["success", "failed"]
    assert conn.execute("SELECT COUNT(*) FROM sync_runs").fetchone()[0] == 0


def test_run_sync_runs_brokers_before_fx_and_prices(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    jobs = [FakeJob("ibkr"), FakeJob("fx"), FakeJob("prices")]

    results = asyncio.run(
        run_sync(["ibkr", "fx", "prices"], ctx, factories=factories_for(*jobs))
    )

    ibkr, fx, _prices = jobs
    assert [r.job for r in results] == ["ibkr", "fx", "prices"]
    assert ibkr.started_at is not None
    assert fx.started_at is not None
    assert ibkr.started_at <= fx.started_at


def test_phase_two_runs_even_when_phase_one_failed(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    jobs = [FakeJob("ibkr", raises=RuntimeError("broker down")), FakeJob("prices")]

    results = asyncio.run(
        run_sync(["ibkr", "prices"], ctx, factories=factories_for(*jobs))
    )

    assert [(r.job, r.status) for r in results] == [
        ("ibkr", "failed"),
        ("prices", "success"),
    ]
    assert jobs[1].started_at is not None, "prices ran despite the broker failure"


def test_run_sync_reports_a_name_without_a_registered_factory(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """A half-filled registry is a configuration problem, not a silent success."""
    ctx = make_ctx()

    results = asyncio.run(
        run_sync(["ibkr", "fx"], ctx, factories=factories_for(FakeJob("fx")))
    )

    assert [(r.job, r.status) for r in results] == [
        ("ibkr", "failed"),
        ("fx", "success"),
    ]
    assert results[0].details["error_kind"] == "config"
    assert exit_code(results) == 2
    rows = conn.execute("SELECT job, status FROM sync_runs ORDER BY job").fetchall()
    assert [(r["job"], r["status"]) for r in rows] == [
        ("fx", "success"),
        ("ibkr", "failed"),
    ]


def test_a_factory_that_raises_does_not_abort_the_run(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """Building a job is as failure-prone as running it: a broker wants credentials."""
    ctx = make_ctx()

    def broken_factory(_ctx: SyncContext) -> FakeJob:
        raise ConfigError("ibkr token missing")

    factories: dict[str, JobFactory] = {
        "ibkr": broken_factory,
        **factories_for(FakeJob("prices")),
    }

    results = asyncio.run(run_sync(["ibkr", "prices"], ctx, factories=factories))

    assert [(r.job, r.status) for r in results] == [
        ("ibkr", "failed"),
        ("prices", "success"),
    ]
    assert results[0].details["error_kind"] == "config"
    assert exit_code(results) == 2
    stuck = conn.execute("SELECT COUNT(*) FROM sync_runs WHERE status = 'running'")
    assert stuck.fetchone()[0] == 0


def test_a_job_is_journalled_under_the_name_that_was_requested(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """The registry key is the name; a job that calls itself otherwise does not win.

    ``--jobs ibkr`` has to leave a row called ``ibkr``, whatever the factory
    behind that key hands back, or the requested job looks like it never ran.
    """
    ctx = make_ctx()
    factories: dict[str, JobFactory] = {"ibkr": lambda _ctx: FakeJob("something-else")}

    results = asyncio.run(run_sync(["ibkr"], ctx, factories=factories))

    assert [(r.job, r.status) for r in results] == [("ibkr", "success")]
    assert results[0].details["reported_job"] == "something-else"
    assert conn.execute("SELECT job FROM sync_runs").fetchone()[0] == "ibkr"


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(1)])
def test_an_interrupt_while_building_a_job_is_recorded_before_it_propagates(
    make_ctx: Callable[..., SyncContext],
    conn: sqlite3.Connection,
    interrupt: BaseException,
) -> None:
    """Building a job is guarded exactly like running one, interrupts included."""
    ctx = make_ctx()

    def broken_factory(_ctx: SyncContext) -> FakeJob:
        raise interrupt

    with pytest.raises(type(interrupt)):
        asyncio.run(run_sync(["ibkr"], ctx, factories={"ibkr": broken_factory}))

    row = conn.execute("SELECT job, status, details FROM sync_runs").fetchone()
    assert (row["job"], row["status"]) == ("ibkr", "failed")
    assert json.loads(row["details"])["error_kind"] == "cancelled"


def test_a_job_raising_its_own_timeout_keeps_its_own_message(
    make_ctx: Callable[..., SyncContext],
) -> None:
    """``asyncio.TimeoutError`` is ``TimeoutError``; only our window means timeout."""
    ctx = make_ctx()
    own = TimeoutError("read timed out for https://flex.example/api?token=SUPERSECRET")

    results = asyncio.run(run_phase([FakeJob("ibkr", raises=own)], ctx))

    assert results[0].status == "failed"
    assert "TimeoutError: read timed out" in results[0].details["error"]
    assert "SUPERSECRET" not in results[0].details["error"]
    assert "error_kind" not in results[0].details, "not our timeout"


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(1)])
def test_an_interrupt_closes_the_row_before_it_propagates(
    make_ctx: Callable[..., SyncContext],
    conn: sqlite3.Connection,
    interrupt: BaseException,
) -> None:
    ctx = make_ctx()

    with pytest.raises(type(interrupt)):
        asyncio.run(run_phase([FakeJob("fx", raises=interrupt)], ctx))

    row = conn.execute("SELECT status, details FROM sync_runs").fetchone()
    assert row["status"] == "failed"
    assert json.loads(row["details"])["error_kind"] == "cancelled"


def test_an_unusable_job_status_is_recorded_as_failed(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """``sync_runs`` only accepts four statuses, and ``running`` is not a verdict."""
    ctx = make_ctx()
    job = FakeJob("fx", result=JobResult(job="fx", status="partial", rows_written=3))

    results = asyncio.run(run_phase([job], ctx))

    assert results[0].status == "failed"
    assert results[0].details["reported_status"] == "partial"
    row = conn.execute("SELECT status FROM sync_runs").fetchone()
    assert row["status"] == "failed"
    assert exit_code(results) == 3


def test_a_journal_write_that_fails_still_closes_the_row(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """Details that will not serialise must not leave the row stuck on ``running``."""
    ctx = make_ctx()
    unserialisable = JobResult(
        job="fx", status="success", rows_written=2, details={"blob": object()}
    )

    results = asyncio.run(run_phase([FakeJob("fx", result=unserialisable)], ctx))

    assert results[0].status == "success"
    row = conn.execute("SELECT status, details FROM sync_runs").fetchone()
    assert row["status"] == "success"
    assert "error" in json.loads(row["details"])


def test_a_job_supplied_duration_is_left_alone(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx()
    counted = JobResult(job="fx", status="success", details={"duration_s": 42})

    results = asyncio.run(run_phase([FakeJob("fx", result=counted)], ctx))

    assert results[0].details["duration_s"] == 42
    assert json.loads(conn.execute("SELECT details FROM sync_runs").fetchone()[0]) == {
        "duration_s": 42
    }


def test_a_result_is_attributed_to_the_job_that_ran(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    """The row is opened under ``job.name``; the result may not claim another name."""
    ctx = make_ctx()
    mislabelled = JobResult(job="something-else", status="success")

    results = asyncio.run(run_phase([FakeJob("fx", result=mislabelled)], ctx))

    assert results[0].job == "fx"
    assert results[0].details["reported_job"] == "something-else"
    assert conn.execute("SELECT job FROM sync_runs").fetchone()[0] == "fx"


def test_credentials_in_a_url_are_redacted(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx()
    leaky = RuntimeError("GET https://user:HUNTER2@flex.example/api failed")

    results = asyncio.run(run_phase([FakeJob("ibkr", raises=leaky)], ctx))

    stored = str(conn.execute("SELECT details FROM sync_runs").fetchone()["details"])
    assert "HUNTER2" not in results[0].details["error"]
    assert "<redacted>@" in results[0].details["error"]
    assert "HUNTER2" not in stored


def test_a_database_without_the_schema_is_a_config_error(
    make_ctx: Callable[..., SyncContext], tmp_path: Path
) -> None:
    """The first cron run on a fresh install must not claim the database is locked.

    ``_open_row`` is the first thing that touches the file, so an uninitialised
    database fails there and nowhere else. ``no such table`` is a setup problem
    with a command that fixes it, not a busy database to retry later.
    """
    ctx = make_ctx()
    ctx.db_path = tmp_path / "uninitialised.db"

    results = asyncio.run(run_phase([FakeJob("fx")], ctx))

    assert results[0].status == "failed"
    assert results[0].details["error_kind"] == "config"
    assert "init-db" in str(results[0].details["hint"])
    assert exit_code(results) == 2


def test_a_database_another_writer_holds_is_still_reported_as_locked(
    make_ctx: Callable[..., SyncContext],
    core_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The genuine article: another connection holds the write lock."""
    ctx = make_ctx()

    def impatient(path: Path) -> sqlite3.Connection:
        # The project-wide busy timeout is five seconds, which is right in
        # production and five seconds of nothing here.
        conn = connect(path)
        conn.execute("PRAGMA busy_timeout=50")
        return conn

    monkeypatch.setattr("yap.core.sync.context.connect", impatient)
    blocker = connect(core_db)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        results = asyncio.run(run_phase([FakeJob("fx")], ctx))
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    assert results[0].status == "failed"
    assert results[0].details["error_kind"] == "db_locked"
    assert "hint" not in results[0].details
    assert exit_code(results) == 4


def test_a_locked_database_is_reported_as_such(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    locked = sqlite3.OperationalError("database is locked")

    results = asyncio.run(run_phase([FakeJob("prices", raises=locked)], ctx))

    assert results[0].details["error_kind"] == "db_locked"
    assert exit_code(results) == 4


def test_a_config_error_is_reported_as_such(
    make_ctx: Callable[..., SyncContext],
) -> None:
    ctx = make_ctx()
    broken = ConfigError("ibkr token missing")

    results = asyncio.run(run_phase([FakeJob("ibkr", raises=broken)], ctx))

    assert results[0].details["error_kind"] == "config"
    assert exit_code(results) == 2


def test_a_query_string_never_reaches_the_journal_or_the_log(
    make_ctx: Callable[..., SyncContext],
    conn: sqlite3.Connection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx = make_ctx()

    with caplog.at_level(logging.DEBUG):
        results = asyncio.run(
            run_phase([FakeJob("ibkr", raises=RuntimeError(LEAKY_MESSAGE))], ctx)
        )

    stored = str(conn.execute("SELECT details FROM sync_runs").fetchone()["details"])
    assert "SUPERSECRET" not in results[0].details["error"]
    assert "?<redacted>" in results[0].details["error"]
    assert "SUPERSECRET" not in stored
    assert "SUPERSECRET" not in caplog.text


def test_exit_codes() -> None:
    ok = JobResult(job="fx", status="success")
    skipped = JobResult(job="prices", status="skipped")
    boom = JobResult(job="prices", status="failed", details={"error": "x"})
    config_error = failed("ibkr", RuntimeError("no token"), kind="config")
    locked = failed("fx", RuntimeError("database is locked"), kind="db_locked")

    assert exit_code([]) == 0
    assert exit_code([ok, skipped]) == 0
    assert exit_code([ok, boom]) == 1
    assert exit_code([boom]) == 3
    assert exit_code([ok, config_error]) == 2
    assert exit_code([ok, boom, locked]) == 4


def test_exit_code_precedence_when_several_apply() -> None:
    """db_locked (4) > config (2) > all failed (3) > any failed (1) > 0."""
    ok = JobResult(job="fx", status="success")
    boom = JobResult(job="prices", status="failed", details={"error": "x"})
    config_error = failed("ibkr", RuntimeError("no token"), kind="config")
    locked = failed("fx", RuntimeError("database is locked"), kind="db_locked")

    assert exit_code([config_error, locked]) == 4, "db_locked beats config"
    assert exit_code([boom, config_error]) == 2, "config beats all-failed"
    assert exit_code([boom, config_error, ok]) == 2, "config beats any-failed"
    assert exit_code([boom, locked]) == 4, "db_locked beats all-failed"


def test_failed_builds_a_result_with_the_error_kind() -> None:
    result = failed("ibkr", ValueError("nope"), kind="config")

    assert result.status == "failed"
    assert result.details == {"error": "ValueError: nope", "error_kind": "config"}
