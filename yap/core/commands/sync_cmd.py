"""``python -m yap.core.cli sync`` -- the entry point cron and launchd call.

Exit codes (spec): 0 ok, 1 partial, 2 configuration problem, 3 every job
failed, 4 the database was locked. They come from
:func:`~yap.core.sync.orchestrator.exit_code`, which reads the results,
so what the journal says and what the shell sees can never disagree.

Nothing from the configuration is printed or logged here except the database
file: a token, a URL with a query string, or a log directory in a cron mail is
exactly the leak the sync layer's redaction exists to prevent, and the one
value an operator needs to make sense of the summary is which database it was
written to.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from yap.core.cli import EXIT_CONFIG, target_db
from yap.core.config import Config, ConfigError, load_config
from yap.core.logging_setup import setup_logging
from yap.core.sources.http import HostLimits
from yap.core.sync.context import SyncContext, sync_context
from yap.core.sync.jobs import job_factories
from yap.core.sync.orchestrator import (
    all_jobs,
    exit_code,
    explain_sync,
    expand_job_names,
    run_sync,
)

NAME = "sync"
HELP = "fetch broker transactions, FX rates and prices into the database"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--jobs",
        default="all",
        help=f"comma-separated job names ({', '.join(all_jobs())}) or 'all' (default: all)",
    )
    parser.add_argument(
        "--since", default=None, help="override the start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--assets",
        default="",
        help="comma-separated identifiers to restrict the prices job to",
    )
    parser.add_argument(
        "--timeout", type=float, default=None, help="per-job timeout (s)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="fetch everything, write nothing"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="plan every job and print what it would fetch; fetches nothing",
    )
    parser.add_argument(
        "--json-logs", action="store_true", help="one JSON object per log line"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")


def run(args: argparse.Namespace) -> int:
    """Run the requested jobs and return the orchestrator's verdict.

    Everything that can go wrong before the first job starts -- an unreadable
    config, an unknown job name, a timeout that is not a timeout -- is exit code
    2 and one line on stderr, never a traceback: this runs from launchd, where a
    traceback is a mail nobody reads and a wrong exit code is a run nobody
    notices.
    """
    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 - a bad config is exit code 2
        print(f"configuration error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    try:
        log = setup_logging(
            log_dir=config.sync.log_dir, json_logs=args.json_logs, verbose=args.verbose
        )
    except OSError as exc:
        # A log directory that cannot be created is a misconfigured path, and
        # there is no logger yet to say so with. The directory is named because
        # it is the one thing the operator has to fix, and naming it is the
        # whole point of the message.
        print(
            f"configuration error: cannot write logs to {config.sync.log_dir}: {exc}",
            file=sys.stderr,
        )
        return EXIT_CONFIG

    try:
        names = expand_job_names(str(args.jobs).split(","))
        if args.timeout is not None:
            # Config is frozen; an override is a new object, never an
            # assignment. It goes through the same validation the file does, so
            # ``--timeout 0`` cannot do what a ``0`` in the config may not.
            config = replace(
                config, sync=replace(config.sync, job_timeout_seconds=_timeout(args))
            )
        # The config loaded above, not a second read of the file: one run must
        # act on one configuration.
        target = target_db(args, config)
    except (ValueError, ConfigError) as exc:
        log.error("%s", exc)
        return EXIT_CONFIG

    if args.explain:
        return _explain(args, config, names, target, log)
    return asyncio.run(_sync(args, config, names, target, log))


def _timeout(args: argparse.Namespace) -> float:
    """``--timeout`` as a usable window, or a ``ValueError`` naming the flag."""
    timeout = float(args.timeout)
    if timeout <= 0:
        raise ValueError(f"--timeout must be greater than 0, not {args.timeout}")
    return timeout


async def _sync(
    args: argparse.Namespace,
    config: Config,
    names: tuple[str, ...],
    target: Path,
    log: logging.Logger,
) -> int:
    """One context, the requested jobs, a summary, the exit code."""
    async with sync_context(
        config,
        db_path=target,
        today=date.today().isoformat(),
        log=log,
        since=args.since,
        dry_run=args.dry_run,
        asset_filter=tuple(str(args.assets).split(",")),
    ) as ctx:
        results = await run_sync(names, ctx, factories=job_factories())

    print(f"sync: {len(results)} jobs against {target}")
    for result in results:
        duration = result.details.get("duration_s", "?")
        print(
            f"  {result.job:<14}{result.status:<9}"
            f"{result.rows_written:>7} rows  {duration}s"
        )
        # The one thing a failure carries that is worth a second line: what to
        # do about it. Only the orchestrator sets it, and never from the config.
        hint = result.details.get("hint")
        if hint:
            print(f"    {hint}")
    return exit_code(results)


def _explain(
    args: argparse.Namespace,
    config: Config,
    names: tuple[str, ...],
    target: Path,
    log: logging.Logger,
) -> int:
    """Plan every requested job with no HTTP session, no browser, no fetch call.

    Built by hand rather than through ``sync_context()``: that context
    manager's one job beyond assembling ``SyncContext`` is ``make_session()``,
    opening an ``aiohttp.ClientSession`` -- exactly the network session
    ``--explain`` must not open. ``fetch`` is set to a guard that raises if
    anything ever reaches it; no path an ``explain()`` method takes calls it,
    so the guard should never trigger.

    Nothing is written here either: like ``--dry-run``, ``--explain`` leaves
    no ``sync_runs`` row -- ``explain_sync`` never opens one -- so the exit
    code is always 0. A job whose factory could not even be built (bad broker
    credentials, say) is still named and reported in the printed output,
    rather than turned into a non-zero exit: there is no run and no journal
    entry to reconcile a failing exit code against.
    """
    ctx = SyncContext(
        config=config,
        db_path=target,
        session=None,
        limits=HostLimits(),
        today=date.today().isoformat(),
        log=log,
        since=args.since,
        dry_run=True,
        asset_filter=tuple(a for a in str(args.assets).split(",") if a),
        fetch=_unreachable_fetch,
    )
    results = explain_sync(names, ctx, factories=job_factories())

    print(f"sync --explain: {len(results)} jobs against {target}")
    for result in results:
        print(f"  {result.job:<14}{result.status}")
        for key, value in sorted(result.details.items()):
            print(f"    {key}: {value}")
    return 0


async def _unreachable_fetch(*_args: object, **_kwargs: object) -> str:
    """The ``fetch`` an explain context carries. Calling it is always a bug."""
    raise RuntimeError("--explain must not perform a fetch")
