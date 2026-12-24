"""``cli import FORMAT FILE`` -- the same path the UI uploader uses.

All the work lives in :mod:`yap.core.imports`; this module is argument
handling and a report. The file is ``import_cmd`` because ``import`` is a
keyword and ``from yap.core.commands import import`` cannot be written.

:func:`~yap.core.imports.import_file` takes an open connection and the
file *bytes* -- the Streamlit uploader never has a path -- so this command reads
the file itself. The positional format is passed as ``platform_hint``, so
auto-detection can never quietly contradict what the user asked for: a hint the
headers disagree with raises inside ``imports``, and that is a usage error here.

Exit codes: 0 when every parsed row landed, 1 when the file had rows this
import rejected, 2 for anything the user can fix in the command line -- a path
that is not a readable workbook, a ``--min-date`` that is not a date, a format
the file is not. Duplicates are *skipped*, not rejected: re-importing last
month's statement is a normal, clean run.

Nothing from the configuration is printed except the database file, for the
same reason ``sync`` prints nothing else: a cron mail is not a place for a
token.
"""

from __future__ import annotations

import argparse
import logging
import sys
from contextlib import closing
from datetime import date
from pathlib import Path

from yap.core import connectors
from yap.core.cli import EXIT_CONFIG, EXIT_OK, EXIT_PARTIAL, target_db
from yap.core.db.connection import connect
from yap.core.imports import default_platform, import_file

NAME = "import"
HELP = "import a statement file"

#: ``imports.import_file``'s own defaults, repeated so ``--help`` states them.
DEFAULT_CURRENCY = "EUR"

#: How many rejected rows are printed before the rest are counted. Enough to
#: see the pattern and fix the file; not enough to bury the summary line.
MAX_REPORTED_ERRORS = 5

#: A child of the ``yap`` logger, so ``--verbose`` reaches it.
LOGGER_NAME = "yap.import"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "format", choices=tuple(connectors.importers()), help="statement format"
    )
    parser.add_argument("file", help="path to the statement file")
    parser.add_argument(
        "--platform",
        default=None,
        help="platform name for P2P rows (default: the format's own platform)",
    )
    parser.add_argument(
        "--currency",
        default=None,
        help=(
            "currency for files that do not carry one, e.g. some "
            f"(default: {DEFAULT_CURRENCY})"
        ),
    )
    parser.add_argument(
        "--min-date",
        default=None,
        help="ignore statement rows dated before this day (YYYY-MM-DD)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")


def run(args: argparse.Namespace) -> int:
    """Import one statement file and report what it did."""
    log = logging.getLogger(LOGGER_NAME)
    if getattr(args, "verbose", False):
        # This project only, never the root logger: DEBUG on root makes the
        # HTTP libraries print the headers they send.
        logging.getLogger("yap").setLevel(logging.DEBUG)

    path = Path(args.file).expanduser()
    data = _read(path)
    if data is None:
        return EXIT_CONFIG
    if _bad_min_date(args.min_date):
        print(f"--min-date must be an ISO date, not {args.min_date!r}", file=sys.stderr)
        return EXIT_CONFIG

    target = target_db(args)
    if not target.exists():
        # ``connect`` would create the file; importing into a database that did
        # not exist a moment ago cannot be what was meant.
        print(f"No database at {target}; run `init-db` first.", file=sys.stderr)
        return EXIT_CONFIG

    log.debug("importing %s as %s into %s", path.name, args.format, target)
    with closing(connect(target)) as conn:
        try:
            # ``import_file`` writes inside ``ledger.upsert_records``, which
            # opens its own BEGIN IMMEDIATE and commits or rolls back as one.
            # A transaction here would only nest a second one around it.
            report = import_file(
                conn,
                data,
                path.name,
                args.format,
                currency=args.currency or DEFAULT_CURRENCY,
                platform=args.platform or default_platform(args.format),
                min_date=args.min_date,
            )
        except ValueError as exc:
            # The hint contradicts the headers -- the user named the wrong
            # format, which is a usage error and not a failed import.
            print(f"{exc}", file=sys.stderr)
            return EXIT_CONFIG

    if report.detected_format is None:
        print(f"{path}: not a readable {args.format} statement", file=sys.stderr)
        _print_errors(report.errors)
        return EXIT_CONFIG

    print(
        f"import {path.name} as {report.detected_format} into {target}: "
        f"{report.parsed} parsed, {report.inserted} inserted, "
        f"{report.skipped} duplicates, {len(report.errors)} rejected"
    )
    _print_errors(report.errors)
    return EXIT_PARTIAL if report.errors else EXIT_OK


def _read(path: Path) -> bytes | None:
    """The file's bytes, or ``None`` after saying on stderr why there are none.

    Every failure names the path: this runs from a shell, where "no such file"
    without the path it tried is the least useful message there is. A traceback
    out of ``read_bytes`` would be worse still.
    """
    if not path.exists():
        print(f"No such file: {path}", file=sys.stderr)
        return None
    if path.is_dir():
        print(f"{path} is a directory, not a statement file", file=sys.stderr)
        return None
    try:
        data = path.read_bytes()
    except OSError as exc:
        print(f"Cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
        return None
    if not data:
        print(f"{path} is empty", file=sys.stderr)
        return None
    return data


def _bad_min_date(value: str | None) -> bool:
    """Whether ``--min-date`` was given and is not an ISO date.

    The parsers compare it as a string against ISO dates, so a value that is
    not one would not raise -- it would silently keep or drop every row.
    """
    if value is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return True
    return False


def _print_errors(errors: list[str]) -> None:
    """The first few rejected rows on stderr, then a count of the rest."""
    for reason in errors[:MAX_REPORTED_ERRORS]:
        print(f"  rejected: {reason}", file=sys.stderr)
    remaining = len(errors) - MAX_REPORTED_ERRORS
    if remaining > 0:
        print(f"  ... and {remaining} more", file=sys.stderr)
