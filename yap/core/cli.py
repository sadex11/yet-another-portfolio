"""``python -m yap.core.cli`` -- the entry point cron and the UI use.

Poetry runs in ``package-mode = false``, so there is no console script: ``-m``
is the interface. Subcommands are registered in :data:`SUBCOMMANDS` rather
than written into the parser, so later milestones can add ``sync``, ``import``
and ``enrich`` without touching this file's parser code.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from yap.core import connectors, read_api
from yap.core.config import Config, ConfigError, load_config
from yap.core.db.connection import connect, db_path, require_sqlite
from yap.core.db.migrations import apply_migrations, current_version
from yap.core.metrics.trading_calendar import previous_business_day
from yap.core.models import PriceSource
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import fx as fx_repo
from yap.core.repositories import prices as prices_repo

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_CONFIG = 2
EXIT_FAILED = 3
EXIT_LOCKED = 4

logger = logging.getLogger("yap")

AddArguments = Callable[[argparse.ArgumentParser], None]
Handler = Callable[[argparse.Namespace], int]


@dataclass(frozen=True, slots=True)
class Subcommand:
    """One CLI verb: how to configure its parser and what to run."""

    name: str
    help: str
    add_arguments: AddArguments
    handler: Handler


#: The registration point. Later plans call :func:`register`; nothing here has
#: to change for a new verb to appear in ``--help``.
SUBCOMMANDS: dict[str, Subcommand] = {}


def register(command: Subcommand, *, replace: bool = False) -> None:
    """Add a subcommand; refuse to shadow one that is already registered.

    Two modules claiming the same verb is a wiring bug, and the one that
    imported last would win silently. Callers that mean to override — a test,
    a plugin replacing a built-in — pass ``replace=True`` and say so.
    """
    if command.name in SUBCOMMANDS and not replace:
        raise ValueError(
            f"Subcommand {command.name!r} is already registered; "
            "pass replace=True to override it"
        )
    SUBCOMMANDS[command.name] = command


def register_connector_commands() -> None:
    """Add the verbs connectors bring: ``COMMANDS`` in their ``commands.py``."""
    for item in connectors.load().values():
        if not (item.path / "commands.py").is_file():
            continue
        try:
            for command in connectors.module(item, "commands").COMMANDS:
                register(command, replace=True)
        except Exception as exc:  # noqa: BLE001 - one bad connector, not the CLI
            logger.warning("commands of connector %s not loaded: %s", item.name, exc)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser from whatever is registered right now."""
    parser = argparse.ArgumentParser(
        prog="python -m yap.core.cli",
        description="Yet Another Portfolio maintenance commands.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="database file (overrides $YAP_DB and the config)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="log at DEBUG instead of INFO"
    )
    subparsers = parser.add_subparsers(dest="command")
    for command in sorted(SUBCOMMANDS.values(), key=lambda item: item.name):
        child = subparsers.add_parser(command.name, help=command.help)
        command.add_arguments(child)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit code."""
    try:
        register_connector_commands()
    except connectors.ConnectorError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse exits on ``--help`` (0) and on a usage error (2, which is
        # exactly EXIT_CONFIG). Returning the code instead of letting the
        # exception escape keeps ``main(argv)`` callable in-process.
        return int(exc.code or EXIT_OK)
    # ``--verbose`` turns *this project* up, never the root logger: DEBUG on
    # root makes urllib3 print every header it sends, which is how a Flex token
    # ends up in a cron log.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    command = SUBCOMMANDS.get(args.command or "")
    if command is None:
        parser.print_help()
        return EXIT_CONFIG

    try:
        return command.handler(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except sqlite3.OperationalError as exc:
        if _is_locked(exc):
            print(f"Database is locked: {exc}", file=sys.stderr)
            return EXIT_LOCKED
        if _is_unopenable(exc):
            print(f"Configuration error: {exc}", file=sys.stderr)
            return EXIT_CONFIG
        print(f"Database error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - the CLI turns anything into a code
        logger.exception("%s failed", args.command)
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return EXIT_FAILED


def _is_locked(exc: sqlite3.OperationalError) -> bool:
    """Whether ``exc`` is SQLite refusing a lock rather than a real error.

    The error code is the reliable signal: the message is localised in no
    SQLite build today but is not part of the API, so it is only the fallback
    for a driver that leaves ``sqlite_errorcode`` at 0.
    """
    code = getattr(exc, "sqlite_errorcode", 0)
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    return code == 0 and "locked" in str(exc).lower()


def _is_unopenable(exc: sqlite3.OperationalError) -> bool:
    """Whether ``exc`` is SQLite failing to open the file at all.

    A bad path, a permission problem, or a path component that is not a
    directory are all a config mistake by the caller, not an internal app
    failure, so they exit like one. As with :func:`_is_locked`, the error
    code is the reliable signal and the message is only the fallback for a
    driver that leaves ``sqlite_errorcode`` at 0.
    """
    code = getattr(exc, "sqlite_errorcode", 0)
    if code == sqlite3.SQLITE_CANTOPEN:
        return True
    return code == 0 and "unable to open database file" in str(exc).lower()


def target_db(args: argparse.Namespace, config: Config | None = None) -> Path:
    """The database this invocation works on: ``--db``, then env var, then config.

    An explicit flag outranks the environment. ``db_path`` puts
    ``$YAP_DB`` first — right for every other entry point, where there is
    no flag to state an intent — so ``--db`` is resolved before it is consulted.

    **Every registered handler must resolve its database through this call.**
    ``--db`` is a global flag, parsed once by :func:`build_parser`, so a handler
    that reached for ``db_path()`` or the config on its own would silently
    ignore it — and a ``sync`` writing to a different file than the ``status``
    beside it is the kind of bug nobody finds until the numbers disagree.

    A handler that has already loaded the config passes it in rather than
    paying for a second read of the file: one invocation reading its
    configuration twice can see two different files if the first read is what
    it is acting on.
    """
    if args.db:
        return Path(args.db).expanduser()
    return db_path((config or load_config()).db_path)


def _add_init_db(parser: argparse.ArgumentParser) -> None:
    """``init-db`` takes no arguments of its own."""


def _init_db(args: argparse.Namespace) -> int:
    target = target_db(args)
    conn = connect(target)
    try:
        try:
            require_sqlite(conn)
        except RuntimeError as exc:
            # An interpreter too old to run the schema is an environment
            # problem, not a failed job: say what is missing and stop.
            print(f"Unsupported SQLite: {exc}", file=sys.stderr)
            return EXIT_CONFIG
        applied = apply_migrations(conn)
        version = current_version(conn)
    finally:
        conn.close()
    print(f"Database ready at {target} (schema version {version}).")
    if applied:
        print(f"Applied migrations: {', '.join(str(item) for item in applied)}")
    return EXIT_OK


def _add_status(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--as-of",
        default=None,
        help="the day to judge staleness against (default: today)",
    )


def _status(args: argparse.Namespace) -> int:
    target = target_db(args)
    try:
        as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
    except ValueError:
        print(f"--as-of must be an ISO date, not {args.as_of!r}", file=sys.stderr)
        return EXIT_CONFIG

    if not target.exists():
        # ``connect`` would create the file and its parent directory. A report
        # on a database that did not exist a moment ago is a lie, and the empty
        # file it leaves behind makes the next `init-db` look like an upgrade.
        print(f"No database at {target}; run `init-db` first.", file=sys.stderr)
        return EXIT_CONFIG

    conn = connect(target)
    try:
        version = current_version(conn)
        if version == 0:
            print(
                f"No Yet Another Portfolio schema in {target}; run `init-db` first.",
                file=sys.stderr,
            )
            return EXIT_CONFIG

        counts = {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("assets", "transactions", "prices", "fx_rates")
        }
        newest = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
        stale = read_api.staleness(conn, as_of)
        last_sync = read_api.last_sync(conn)
        priced, gaps = _price_gaps(conn, previous_business_day(as_of).isoformat())
        fx_rows = [
            (quote, fx_repo.coverage(conn, quote)) for quote in fx_repo.quotes(conn)
        ]
        mismatches = conn.execute(
            "SELECT DISTINCT a.identifier, a.currency, p.currency AS price_currency "
            "FROM assets a JOIN prices p ON p.asset_id = a.id "
            "WHERE a.currency <> p.currency"
        ).fetchall()
    finally:
        conn.close()

    print(f"Database: {target} (schema version {version})")
    for table, count in counts.items():
        print(f"  {table:<14}{count:>8}")
    print(f"  newest price  {newest or '(none)':>8}")
    print(f"  data is {_freshness(stale, as_of)}")

    print("")
    print(f"Price coverage ({priced} priced assets):")
    if gaps:
        for identifier, detail in gaps:
            print(f"  {identifier:<20}{detail}")
    elif priced:
        print("  every priced asset is current")
    else:
        print("  (no priced assets)")

    print("")
    print("FX coverage:")
    if fx_rows:
        for quote, span in fx_rows:
            print(f"  {quote:<20}{span.first or '(none)'} .. {span.last or '(none)'}")
    else:
        print("  (none)")

    print("")
    print("Last run per job:")
    print(
        last_sync.to_string(index=False) if not last_sync.empty else "  (never synced)"
    )

    for row in mismatches:
        print(
            f"  warning: {row['identifier']} is quoted in {row['price_currency']} "
            f"but its asset currency is {row['currency']}"
        )

    failed = not last_sync.empty and bool((last_sync["status"] == "failed").any())
    return EXIT_PARTIAL if stale is not None or failed else EXIT_OK


def _freshness(stale: read_api.Staleness | None, as_of: date) -> str:
    """One line saying whether the data is fresh, and if not, why not.

    The reason comes from :func:`read_api.staleness`, which is also what the
    flag is derived from, so the sentence can never contradict the exit code.
    A freshly migrated database holds every close the legacy file had and has
    never run a sync, which is the ``no_successful_run`` case: saying that
    beats a bare "STALE" the row counts above do not explain.
    """
    if stale is None:
        return f"fresh as of {as_of.isoformat()}"
    reasons = {
        "no_prices": "no prices stored yet; run `sync`",
        "behind": f"newest close {stale.newest_close} is behind {stale.expected}",
        "no_successful_run": "no successful prices run yet; run `sync`",
    }
    return f"STALE as of {as_of.isoformat()}: {reasons[stale.reason]}"


def _price_gaps(
    conn: sqlite3.Connection, business_day: str
) -> tuple[int, list[tuple[str, str]]]:
    """How many assets are priced, and which of them are behind ``business_day``."""
    priced = 0
    gaps: list[tuple[str, str]] = []
    for asset in assets_repo.list_assets(conn):
        if asset.price_source is PriceSource.NONE:
            continue
        priced += 1
        span = prices_repo.coverage(conn, asset.id)
        if span.last is None:
            gaps.append((asset.identifier, "no prices"))
        elif span.last < business_day:
            gaps.append((asset.identifier, f"last close {span.last}"))
    return priced, gaps


register(
    Subcommand(
        name="init-db",
        help="create or upgrade the database",
        add_arguments=_add_init_db,
        handler=_init_db,
    )
)
register(
    Subcommand(
        name="status",
        help="print row counts, freshness and the last sync results",
        add_arguments=_add_status,
        handler=_status,
    )
)


# Last, and for its side effect: importing the package registers the verbs the
# sync milestones add (enrich, later sync and import) in SUBCOMMANDS. It sits
# at the bottom because those modules import the names defined above.
from yap.core import commands as _commands  # noqa: E402,F401

if __name__ == "__main__":
    # ``-m`` runs this file as ``__main__``, so every name above belongs to a
    # *second* module object: the ``SUBCOMMANDS`` here is not the dict a verb
    # registered from elsewhere -- by importing ``yap.core.cli`` --
    # filled in. Dispatching through the imported module is what keeps the two
    # from drifting, and a later ``sync`` from being invisible under ``-m``.
    from yap.core.cli import main as _main

    raise SystemExit(_main())
