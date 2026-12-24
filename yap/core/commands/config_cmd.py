"""``cli config check`` -- report whether the config file is usable.

Read-only: it never opens the database and never prints a credential. For each
connector that declares ``[config] required`` keys it says whether the section
is ready, absent (not an error) or present but missing named keys (an error:
someone meant to set it up and did not finish).

Exit codes: 0 when usable, 2 when the file named by ``--path`` does not exist
or is malformed, or a present section is missing keys.

**Never print a credential value.** Lines name a section or a key only;
``[sync]``'s values are the exception, none of them being secret.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from yap.core import connectors
from yap.core.cli import EXIT_CONFIG, EXIT_OK, target_db
from yap.core.config import Config, ConfigError, load_config
from yap.core.db.connection import db_path

NAME = "config"
HELP = "check that the config file is present and each connector section is usable"

#: A child of the ``yap`` logger, so ``--verbose`` reaches it.
LOGGER_NAME = "yap.config"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("action", choices=("check",), help="what to do with the config")
    parser.add_argument(
        "--path", default=None, help="config file to check (default: the usual lookup)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")


def run(args: argparse.Namespace) -> int:
    """Check the config named by ``--path`` (or the usual lookup) and report on it."""
    log = logging.getLogger(LOGGER_NAME)
    if getattr(args, "verbose", False):
        # This project only, never the root logger: DEBUG on root makes the
        # HTTP libraries print the headers they send.
        logging.getLogger("yap").setLevel(logging.DEBUG)

    if args.path is not None:
        path = Path(args.path).expanduser()
        if not path.is_file():
            print(f"No config file at {path}", file=sys.stderr)
            return EXIT_CONFIG

    try:
        config = load_config(args.path)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    log.debug("checked config at %s", config.path or "(none; using defaults)")

    print(f"Config: {config.path or '(none; using defaults)'}")
    for line in describe(config):
        print(f"  {line}")
    print(f"  target database (resolved): {target_db(args, config)}")

    return EXIT_OK if _usable(config) else EXIT_CONFIG


def sections(config: Config) -> list[tuple[str, int, tuple[str, ...]]]:
    """``(section, required key count, missing keys)`` per connector section."""
    found = []
    for item in connectors.load().values():
        if not item.required:
            continue
        values = config.section(item.section)
        missing = tuple(key for key in item.required if not values.get(key))
        found.append((item.section, len(item.required), missing))
    return found


def describe(config: Config) -> list[str]:
    """One line per section: never a value, only section and key names."""
    lines = []
    for name, total, missing in sections(config):
        if len(missing) == total:
            lines.append(f"{name}: not configured")
        elif missing:
            lines.append(f"{name}: present but missing {', '.join(missing)}")
        else:
            lines.append(f"{name}: ready")
    return lines + [
        f"sync: database={db_path(config.db_path)}",
        f"sync: log_dir={config.sync.log_dir}",
        f"sync: display_currencies={', '.join(config.sync.display_currencies)}",
        f"sync: job_timeout_seconds={config.sync.job_timeout_seconds}",
    ]


def _usable(config: Config) -> bool:
    """Whether every *present* connector section is complete."""
    return all(len(m) in (0, total) for _, total, m in sections(config))
