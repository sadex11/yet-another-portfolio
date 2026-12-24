"""``cli download <connector>`` -- fetch a statement, dry-run it.

The Streamlit sidebar starts this as a detached child (see
:mod:`yap.core.sync.trigger`); it can also be run by hand. All the work
is in :mod:`yap.core.downloads.runner`; this module resolves the
database and the configuration and prints one summary line.

Nothing is written to the ledger. The run ends as ``downloaded`` with the
dry-run counts, and the live import is a separate click in the app.

Exit codes: 0 when a file was downloaded and previewed, 1 when the run ended
``login_required`` or ``failed``, 2 for a missing database.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import closing

from yap.core.cli import EXIT_CONFIG, EXIT_OK, EXIT_PARTIAL, target_db
from yap.core import connectors
from yap.core.config import load_config
from yap.core.db.connection import connect
from yap.core.db.migrations import apply_migrations

NAME = "download"
HELP = "download a statement with a browser and preview its import"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "source",
        choices=tuple(connectors.downloads()),
        help="connector to download from",
    )


def run(args: argparse.Namespace) -> int:
    # Imported here so ``cli --help`` does not pay for pandas.
    from yap.core.downloads.runner import run_download

    config = load_config()
    target = target_db(args, config)
    if not target.exists():
        print(f"No database at {target}; run `init-db` first.", file=sys.stderr)
        return EXIT_CONFIG

    with closing(connect(target)) as conn:
        # The first download brings an older
        # schema up to date rather than failing, as ``split`` does.
        apply_migrations(conn)
        try:
            result = run_download(
                conn,
                args.source,
                log_dir=config.sync.log_dir,
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_PARTIAL

    line = f"download {args.source}: {result.status}"
    if result.status == "downloaded":
        p = result.preview
        line += (
            f" {result.file_path}: {p.get('parsed', 0)} parsed, "
            f"{p.get('new', 0)} new, {p.get('duplicates', 0)} duplicates, "
            f"{p.get('error_count', 0)} errors"
        )
    elif result.error:
        line += f" ({result.error})"
    print(line)
    return EXIT_OK if result.status == "downloaded" else EXIT_PARTIAL
