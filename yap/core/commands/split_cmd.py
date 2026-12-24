"""``cli split`` -- list, add or delete an asset's share splits.

The prices job records a split on its own when a source rescales history by a
clean ratio (see :mod:`yap.core.sync.jobs_prices`). This command is for
the rest: a split the job could not see, a ratio it could not snap, or one it
got wrong.

``RATIO`` is new units per old unit: ``80`` when one share became eighty,
``0.1`` for a 10-to-1 reverse split. ``DATE`` is the ex-date, the first day
the asset trades in the new units.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import date

from yap.core.cli import EXIT_CONFIG, EXIT_OK, target_db
from yap.core.db.connection import connect
from yap.core.db.migrations import apply_migrations
from yap.core.models import Asset
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import splits as splits_repo

NAME = "split"
HELP = "list, add or delete share splits (ledger quantities follow them)"

#: What a split typed on the command line is stored under.
MANUAL_SOURCE = "manual"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("action", choices=("list", "add", "delete"))
    parser.add_argument(
        "asset", nargs="?", help="asset identifier or ISIN (all assets for list)"
    )
    parser.add_argument("date", nargs="?", help="ex-date, YYYY-MM-DD")
    parser.add_argument(
        "ratio",
        nargs="?",
        type=float,
        help="new units per old unit: 80 for a 1-to-80 split, 0.1 for 10-to-1",
    )
    parser.add_argument(
        "--class",
        dest="asset_class",
        default=None,
        help="asset class, when the identifier is not unique",
    )
    parser.add_argument("--note", default=None, help="free text stored with it")


def run(args: argparse.Namespace) -> int:
    """Dispatch to the action; usage errors exit with ``EXIT_CONFIG``."""
    with closing(connect(target_db(args))) as conn:
        # Version 2 created ``splits``; this command is often the first thing
        # to touch it, so it brings the schema up to date rather than failing.
        apply_migrations(conn)
        assets = assets_repo.list_assets(conn)
        if args.action == "list":
            return _list(conn, assets, args)
        if args.asset is None or args.date is None:
            print(f"split {args.action} needs ASSET and DATE", file=sys.stderr)
            return EXIT_CONFIG
        if not _is_date(args.date):
            print(f"not a YYYY-MM-DD date: {args.date}", file=sys.stderr)
            return EXIT_CONFIG
        asset = _resolve(assets, args.asset, args.asset_class)
        if asset is None:
            return EXIT_CONFIG
        if args.action == "delete":
            if not splits_repo.delete(conn, asset.id, args.date):
                print(f"no split for {asset.identifier} on {args.date}")
                return EXIT_CONFIG
            print(f"deleted the {asset.identifier} split on {args.date}")
            return EXIT_OK
        if args.ratio is None or args.ratio <= 0 or args.ratio == 1:
            print("split add needs a RATIO above 0 and not 1", file=sys.stderr)
            return EXIT_CONFIG
        split = splits_repo.Split(
            asset_id=asset.id,
            date=args.date,
            ratio=args.ratio,
            source=MANUAL_SOURCE,
            note=args.note,
        )
        if not splits_repo.add(conn, split):
            print(
                f"{asset.identifier} already has a split on {args.date}; "
                "delete it first to change it",
                file=sys.stderr,
            )
            return EXIT_CONFIG
        print(f"recorded a {args.ratio:g} split of {asset.identifier} on {args.date}")
        return EXIT_OK


def _list(
    conn: sqlite3.Connection, assets: list[Asset], args: argparse.Namespace
) -> int:
    asset_ids: list[int] | None = None
    if args.asset is not None:
        asset = _resolve(assets, args.asset, args.asset_class)
        if asset is None:
            return EXIT_CONFIG
        asset_ids = [asset.id]
    frame = splits_repo.fetch(conn, asset_ids=asset_ids)
    if frame.empty:
        print("no splits recorded")
        return EXIT_OK
    names = {
        asset.id: f"{asset.asset_class.value}:{asset.identifier}" for asset in assets
    }
    for record in frame.to_dict("records"):
        note = record["note"]
        suffix = f"  ({note})" if isinstance(note, str) and note else ""
        asset_id = int(record["asset_id"])
        print(
            f"{names.get(asset_id, asset_id)}  {record['date']}  "
            f"x{float(record['ratio']):g}  [{record['source']}]{suffix}"
        )
    return EXIT_OK


def _resolve(assets: list[Asset], wanted: str, asset_class: str | None) -> Asset | None:
    """The one asset ``wanted`` names, by identifier or ISIN; print why not."""
    matches = [
        asset
        for asset in assets
        if wanted in (asset.identifier, asset.isin)
        and (asset_class is None or asset.asset_class.value == asset_class)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        print(f"no asset called {wanted!r}", file=sys.stderr)
    else:
        classes = ", ".join(sorted(asset.asset_class.value for asset in matches))
        print(f"{wanted!r} is ambiguous ({classes}); pass --class", file=sys.stderr)
    return None


def _is_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return len(value) == 10
