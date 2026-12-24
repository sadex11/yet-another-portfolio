"""Runs jobs in two phases and makes sure every one of them leaves a record.

Phase 1 is the brokers: they may create assets and transactions, and phase 2
(FX and prices) has to see those before it decides what history is needed.
Within a phase, jobs run concurrently, and phase 2 runs even when phase 1 left
failures behind -- a broker being down is no reason to stop pricing what is
already in the ledger.

Every job is wrapped in an ``asyncio.timeout`` window and an exception guard,
so one broken scraper cannot take the run -- or its siblings -- down, and a
``sync_runs`` row is written whether the job succeeded, failed, timed out, was
cancelled, could not be built or was never registered. That is the whole
replacement for ``ImportLogger``, which logged SUCCESS even when nothing had
been fetched: **no path through this module leaves a requested job unrecorded**,
and none leaves a row on ``running``.

Two rules about what is recorded:

* A ``--dry-run`` writes **no** ``sync_runs`` row at all. A dry run touches
  nothing in the database, not even the journal; the results still come back to
  the caller, which is what the CLI prints.
* Nothing from the configuration is recorded. ``details`` and the log lines
  carry the job name, the counts, the exception class and a message stripped of
  both places a credential hides in a URL (the query string and the userinfo),
  because an exception raised by an HTTP client quotes the URL it called.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from typing import Protocol, runtime_checkable

from yap.core import connectors
from yap.core.config import ConfigError
from yap.core.models import JobResult
from yap.core.redact import redact_url
from yap.core.repositories import sync_runs
from yap.core.sync.context import SyncContext

#: Phase 2. Phase 1 is every connector with a ``sync.py``, see broker_jobs().
PHASE_2: tuple[str, ...] = ("fx", "prices")


def broker_jobs() -> tuple[str, ...]:
    """Phase 1: they write transactions that phase 2 prices and converts."""
    return tuple(connectors.syncs())


def all_jobs() -> tuple[str, ...]:
    return broker_jobs() + PHASE_2


#: ``details["error_kind"]`` values. The first two map to a dedicated exit
#: code; the others only explain a failure in the journal.
KIND_ERROR = "error"
KIND_CONFIG = "config"
KIND_DB_LOCKED = "db_locked"
KIND_TIMEOUT = "timeout"
KIND_CANCELLED = "cancelled"

#: The statuses a *finished* job may report. ``running`` is the journal's own
#: opening state, not a verdict, so a job that returns it is coerced as well.
TERMINAL_STATUSES: frozenset[str] = frozenset(sync_runs.STATUSES) - {"running"}

#: What SQLite says when another connection holds the write lock.
_LOCK_MARKERS: tuple[str, ...] = ("locked", "busy")

#: What SQLite says when the schema was never created. ``connect`` makes the
#: file on the way past, so a fresh install fails on the first *statement*, not
#: on the open, and the message names the table it could not find.
_MISSING_SCHEMA_MARKERS: tuple[str, ...] = ("no such table",)

#: What to do about that, since the first cron run on a new machine is exactly
#: when it happens and the operator has no reason to guess.
SCHEMA_HINT = "the database has no Yet Another Portfolio schema; run `init-db` (or `migrate`) first"


@runtime_checkable
class Job(Protocol):
    name: str

    async def run(self, ctx: SyncContext) -> JobResult: ...


@runtime_checkable
class Explainable(Protocol):
    """A job that can plan what it would fetch without fetching it.

    Synchronous and DB-only by contract: an ``explain`` implementation must
    never open a network connection, so it never needs ``await``. Not every
    :class:`Job` implements this -- :func:`explain_sync` reports the ones that
    don't as ``skipped`` rather than dropping them.
    """

    def explain(self, ctx: SyncContext) -> JobResult: ...


JobFactory = Callable[[SyncContext], Job]


def safe_reason(exc: BaseException) -> str:
    """``TypeName: message`` with both places a credential hides removed.

    A one-line wrapper around :func:`yap.core.redact.redact_url` --
    the same function ``sources.http.HttpError`` uses on the URL, so the two
    call sites share the exact regex objects and cannot drift apart again.
    """
    return redact_url(f"{type(exc).__name__}: {exc}")


def missing_schema(exc: BaseException) -> bool:
    """Whether ``exc`` is SQLite saying this database was never initialised."""
    return isinstance(exc, sqlite3.OperationalError) and any(
        marker in str(exc).lower() for marker in _MISSING_SCHEMA_MARKERS
    )


def _kind_of(exc: BaseException) -> str:
    """Classify an exception a job raised, for the journal and the exit code.

    A database with no schema is deliberately ``config`` rather than
    ``db_locked``: both surface at the same place -- the first statement this
    run issues -- but "the database was locked" tells the operator to wait for
    a lock that does not exist, while what they have to do is create the
    schema.
    """
    if isinstance(exc, ConfigError):
        return KIND_CONFIG
    if missing_schema(exc):
        return KIND_CONFIG
    if isinstance(exc, sqlite3.OperationalError) and any(
        marker in str(exc).lower() for marker in _LOCK_MARKERS
    ):
        return KIND_DB_LOCKED
    return KIND_ERROR


def failed(job: str, exc: BaseException, *, kind: str = "error") -> JobResult:
    """A uniform failure result. ``kind`` drives the process exit code.

    The message is redacted before it is stored, so a credentialled URL in an
    exception never reaches ``sync_runs.details``.
    """
    details: dict[str, object] = {"error": safe_reason(exc)}
    if kind != KIND_ERROR:
        details["error_kind"] = kind
    return JobResult(job=job, status="failed", details=details)


def expand_job_names(names: Sequence[str]) -> tuple[str, ...]:
    """Resolve ``all`` and validate; order is preserved and duplicates dropped."""
    known = all_jobs()
    resolved: list[str] = []
    for raw in names:
        name = raw.strip()
        if not name:
            continue
        if name == "all":
            resolved.extend(known)
            continue
        if name not in known:
            raise ValueError(
                f"unknown job {name!r}; known jobs: {', '.join(known)}, all"
            )
        resolved.append(name)
    seen: dict[str, None] = {}
    for name in resolved:
        seen.setdefault(name, None)
    return tuple(seen)


def _open_row(ctx: SyncContext, job_name: str) -> int | None:
    """Open the ``running`` row, or ``None`` on a dry run, which journals nothing."""
    if ctx.dry_run:
        return None
    with closing(ctx.connect()) as conn:
        return sync_runs.start(conn, job_name)


def _close_row(
    ctx: SyncContext,
    run_id: int,
    job_name: str,
    status: str,
    rows_written: int,
    details: Mapping[str, object],
) -> None:
    """Close the row, and if that write fails, close it with nothing but the reason.

    The realistic first failure is a job handing back ``details`` that JSON
    cannot serialise, so the retry drops the payload rather than the row: a row
    left on ``running`` would claim forever that the job never came back.
    """
    try:
        with closing(ctx.connect()) as conn:
            sync_runs.finish(
                conn, run_id, status, rows_written=rows_written, details=details
            )
        return
    except Exception as exc:  # noqa: BLE001 - the result must still reach the caller
        ctx.log.error(
            "could not finish the sync_runs row for %s: %s",
            job_name,
            safe_reason(exc),
        )
        reason = safe_reason(exc)
    try:
        with closing(ctx.connect()) as conn:
            sync_runs.finish(
                conn,
                run_id,
                status,
                rows_written=rows_written,
                details={"error": f"details were dropped: {reason}"},
            )
    except Exception as exc:  # noqa: BLE001 - nothing left to try but shout
        ctx.log.error(
            "sync_runs row %s for %s is stuck on 'running': %s",
            run_id,
            job_name,
            safe_reason(exc),
        )


def _record(
    ctx: SyncContext,
    job_name: str,
    run_id: int | None,
    result: JobResult,
    started: float,
) -> JobResult:
    """Close the ``sync_runs`` row and return the result, attributed and timed.

    ``run_id`` is ``None`` on a dry run, which journals nothing. Three things
    are normalised here so that the journal cannot be lied to:

    * the result is attributed to ``job_name`` -- the name the row was opened
      under and the name the caller asked for -- and a differing self-reported
      name is kept in ``details["reported_job"]``;
    * a status outside :data:`TERMINAL_STATUSES` becomes ``failed`` rather than
      a rejected write, with the original in ``details["reported_status"]``;
    * ``duration_s`` is added only when the job did not count something of its
      own under that name.
    """
    details = dict(result.details)
    duration = round(time.monotonic() - started, 3)
    details.setdefault("duration_s", duration)
    if result.job != job_name:
        ctx.log.warning(
            "job %s returned a result labelled %r; recording it as %s",
            job_name,
            result.job,
            job_name,
        )
        details["reported_job"] = result.job
    status = result.status
    if status not in TERMINAL_STATUSES:
        ctx.log.error(
            "job %s reported an unusable status %r; recording it as failed",
            job_name,
            status,
        )
        details.setdefault("error", f"unusable job status {status!r}")
        details["reported_status"] = status
        status = "failed"
    if run_id is not None:
        _close_row(ctx, run_id, job_name, status, result.rows_written, details)
    ctx.log.info(
        "job %s %s (%s rows, %ss)", job_name, status, result.rows_written, duration
    )
    return JobResult(
        job=job_name,
        status=status,
        rows_written=result.rows_written,
        details=details,
    )


def _unopened(ctx: SyncContext, job_name: str, exc: BaseException) -> JobResult:
    """The verdict when the journal itself could not be opened.

    There is no row to write here -- writing one is what just failed -- so the
    classification is all the caller gets, and it decides the exit code. The
    two causes that matter are told apart rather than lumped together: a
    database another process is writing (4: try again in a minute) and one that
    has never been initialised (2, plus the command that fixes it).
    """
    ctx.log.error(
        "could not open a sync_runs row for %s: %s", job_name, safe_reason(exc)
    )
    result = failed(job_name, exc, kind=_kind_of(exc))
    if not missing_schema(exc):
        return result
    ctx.log.error("%s", SCHEMA_HINT)
    return JobResult(
        job=result.job,
        status=result.status,
        details={**result.details, "hint": SCHEMA_HINT},
    )


def _unstarted(
    ctx: SyncContext, job_name: str, exc: BaseException, kind: str
) -> JobResult:
    """Journal a job that never got to run: no factory, or a factory that raised.

    It costs one row and it is the whole point of the module: a job that was
    asked for and did not happen has to be visible in the journal and in the
    exit code, not only in a log line nobody reads.
    """
    ctx.log.error("job %s could not be started: %s", job_name, safe_reason(exc))
    started = time.monotonic()
    try:
        run_id = _open_row(ctx, job_name)
    except Exception as journal_exc:  # noqa: BLE001 - the verdict still stands
        ctx.log.error(
            "could not open a sync_runs row for %s: %s",
            job_name,
            safe_reason(journal_exc),
        )
        return failed(job_name, exc, kind=kind)
    return _record(ctx, job_name, run_id, failed(job_name, exc, kind=kind), started)


async def _run_guarded(job: Job, ctx: SyncContext, job_name: str) -> JobResult:
    """Run one job; never raise on its behalf; always leave it a record.

    ``job_name`` is the name the *caller* asked for -- the registry key, not
    ``job.name`` -- because that is the name the row has to be findable under:
    a factory registered as ``ibkr`` handing back a job that calls itself
    something else would otherwise journal under a name nobody requested, and
    ``--jobs ibkr`` would look like it never ran.

    What travels on is what means the process itself is going away --
    :class:`asyncio.CancelledError`, ``KeyboardInterrupt``, ``SystemExit``. The
    row is closed first, and then the exception is re-raised: swallowing a
    cancellation would leave asyncio with a task that ignored its own cancel,
    and swallowing an interrupt would keep a Ctrl-C from working.
    """
    try:
        run_id = _open_row(ctx, job_name)
    except Exception as exc:  # noqa: BLE001 - an unusable journal is a verdict
        return _unopened(ctx, job_name, exc)

    timeout = float(ctx.config.sync.job_timeout_seconds)
    started = time.monotonic()
    try:
        # ``asyncio.timeout`` rather than ``wait_for`` so that ``expired()``
        # separates our window from a ``TimeoutError`` the job raised itself --
        # on 3.11+ the asyncio and socket timeouts are the same class, and a
        # read timeout of the job's own carries a message worth keeping.
        async with asyncio.timeout(timeout) as window:
            result = await job.run(ctx)
    except TimeoutError as exc:
        if not window.expired():
            ctx.log.error("job %s failed: %s", job_name, safe_reason(exc))
            result = failed(job_name, exc, kind=_kind_of(exc))
        else:
            ctx.log.error("job %s timed out after %ss", job_name, timeout)
            result = JobResult(
                job=job_name,
                status="failed",
                details={
                    "error": f"timeout after {timeout}s",
                    "error_kind": KIND_TIMEOUT,
                },
            )
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as exc:
        _record(
            ctx, job_name, run_id, failed(job_name, exc, kind=KIND_CANCELLED), started
        )
        raise
    except Exception as exc:  # noqa: BLE001 - one job must not abort the run
        ctx.log.error("job %s failed: %s", job_name, safe_reason(exc))
        result = failed(job_name, exc, kind=_kind_of(exc))

    return _record(ctx, job_name, run_id, result, started)


async def run_phase(
    jobs: Sequence[Job], ctx: SyncContext, *, names: Sequence[str] | None = None
) -> list[JobResult]:
    """Run a phase concurrently. Results come back in the order of ``jobs``.

    Each job is guarded before it is gathered, so a failure becomes a result
    rather than an exception and never cancels its siblings.

    ``names`` are the names the caller asked for, positionally matched to
    ``jobs``; each job is journalled under its own when it is omitted.
    """
    if not jobs:
        return []
    labels = list(names) if names is not None else [job.name for job in jobs]
    tasks = [
        asyncio.create_task(_run_guarded(job, ctx, label), name=label)
        for job, label in zip(jobs, labels, strict=True)
    ]
    return list(await asyncio.gather(*tasks))


async def run_sync(
    job_names: Sequence[str],
    ctx: SyncContext,
    *,
    factories: Mapping[str, JobFactory] | None = None,
) -> list[JobResult]:
    """Build the requested jobs and run them, brokers first.

    Phase 2 runs whatever phase 1 did: prices and FX are worth refreshing even
    when a broker import failed.

    Building a job can fail exactly like running one -- a broker's factory
    reads credentials -- so construction is guarded too: the job that could not
    be built becomes a ``failed`` result with a ``sync_runs`` row, in the place
    it would have occupied, and its siblings still run. A name with no factory
    at all is the same verdict (``config``): a half-filled registry must not
    report success.
    """
    if factories is None:
        # Imported here on purpose: sync/jobs.py imports the job modules, which
        # import the Job protocol from this module.
        from yap.core.sync.jobs import job_factories

        factories = job_factories()

    names = expand_job_names(job_names)
    results: list[JobResult] = []
    for phase in (broker_jobs(), PHASE_2):
        # Either a job to run -- under the name it was requested by -- or the
        # verdict on why it will not run, in the order the caller asked for;
        # the two are spliced back together below.
        planned: list[tuple[str, Job] | JobResult] = []
        for name in names:
            if name not in phase:
                continue
            factory = factories.get(name)
            if factory is None:
                missing = LookupError(f"no factory registered for job {name!r}")
                planned.append(_unstarted(ctx, name, missing, KIND_CONFIG))
                continue
            try:
                planned.append((name, factory(ctx)))
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as exc:
                # Symmetric with ``_run_guarded``: the process is going away,
                # but the job that was asked for is recorded before it does.
                _unstarted(ctx, name, exc, KIND_CANCELLED)
                raise
            except Exception as exc:  # noqa: BLE001 - building is a job failure too
                planned.append(_unstarted(ctx, name, exc, _kind_of(exc)))
        pending = [item for item in planned if not isinstance(item, JobResult)]
        ran = iter(
            await run_phase(
                [job for _, job in pending], ctx, names=[name for name, _ in pending]
            )
        )
        for item in planned:
            results.append(item if isinstance(item, JobResult) else next(ran))
    return results


def explain_sync(
    job_names: Sequence[str],
    ctx: SyncContext,
    *,
    factories: Mapping[str, JobFactory] | None = None,
) -> list[JobResult]:
    """Plan every requested job; run none of them; write no ``sync_runs`` row.

    The counterpart to :func:`run_sync` for ``--explain``: no phases (nothing
    here writes anything a later phase could depend on), no journal, no
    ``asyncio`` -- every :class:`Explainable` job plans synchronously. Building
    a job can fail exactly as in ``run_sync`` (a broker factory reads
    credentials), so that is guarded the same way, reusing :func:`failed` and
    :func:`_kind_of` to classify it. A job with no ``explain`` method is
    reported ``skipped`` rather than dropped, so ``--jobs all --explain``
    still names every job it was asked for.
    """
    if factories is None:
        # Imported here on purpose: sync/jobs.py imports the job modules, which
        # import the Job protocol from this module.
        from yap.core.sync.jobs import job_factories

        factories = job_factories()

    names = expand_job_names(job_names)
    results: list[JobResult] = []
    for name in names:
        factory = factories.get(name)
        if factory is None:
            missing = LookupError(f"no factory registered for job {name!r}")
            results.append(failed(name, missing, kind=KIND_CONFIG))
            continue
        try:
            job = factory(ctx)
        except Exception as exc:  # noqa: BLE001 - building is a job failure too
            results.append(failed(name, exc, kind=_kind_of(exc)))
            continue
        explain = getattr(job, "explain", None)
        if not callable(explain):
            results.append(
                JobResult(
                    job=name,
                    status="skipped",
                    details={"reason": "explain not supported"},
                )
            )
            continue
        results.append(explain(ctx))
    return results


def exit_code(results: Sequence[JobResult]) -> int:
    """0 ok / 1 partial / 2 config / 3 all failed / 4 db locked.

    Precedence when several apply, most specific first: db_locked (4) beats
    config (2), which beats all failed (3), which beats any failed (1). A
    locked database says the run could not even record itself and a config
    error says it never could have worked, and both are worth surfacing over
    the plain count of failures.
    """
    if not results:
        return 0
    failures = [r for r in results if r.status == "failed"]
    kinds = {r.details.get("error_kind") for r in failures}
    if KIND_DB_LOCKED in kinds:
        return 4
    if KIND_CONFIG in kinds:
        return 2
    if not failures:
        return 0
    return 3 if len(failures) == len(results) else 1
