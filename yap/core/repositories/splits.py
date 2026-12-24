"""The ``splits`` table: one row per share split (or reverse split) of an asset.

Price sources hand back split-adjusted history -- after a 1:80 split justETF
and yfinance rescale every past close to the new units. The ledger keeps what
the broker recorded (old units), so the read side multiplies each trade
dated before a split by its ratio (:mod:`yap.core.metrics.splits`).

``ratio`` is new units per old unit; ``date`` is the ex-date, the first day
the asset trades in new units.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from yap.core.db.connection import transaction as write_transaction

FETCH_COLUMNS: tuple[str, ...] = ("asset_id", "date", "ratio", "source", "note")


@dataclass(frozen=True, slots=True)
class Split:
    """One stored split."""

    asset_id: int
    date: str
    ratio: float
    source: str
    note: str | None = None


def add(
    conn: sqlite3.Connection, split: Split, *, in_transaction: bool = False
) -> bool:
    """Store ``split``; return ``False`` when that asset already has one that day.

    An existing row is never overwritten: a split recorded by hand must not be
    replaced by one a later sync detects, and a corrected ratio is a delete
    and a re-add, said out loud.

    Raises:
        sqlite3.IntegrityError: a ratio of 1 or below zero, or an unknown asset.
    """
    sql = (
        "INSERT INTO splits (asset_id, date, ratio, source, note) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT (asset_id, date) DO NOTHING"
    )
    values = (split.asset_id, split.date, split.ratio, split.source, split.note)
    if in_transaction:
        return conn.execute(sql, values).rowcount == 1
    with write_transaction(conn) as active:
        return active.execute(sql, values).rowcount == 1


def delete(conn: sqlite3.Connection, asset_id: int, date: str) -> bool:
    """Remove one split; return whether there was one."""
    with write_transaction(conn) as active:
        cursor = active.execute(
            "DELETE FROM splits WHERE asset_id = ? AND date = ?", (asset_id, date)
        )
        return cursor.rowcount == 1


def fetch(
    conn: sqlite3.Connection, asset_ids: Sequence[int] | None = None
) -> pd.DataFrame:
    """Return the splits ordered by asset then date.

    A database that has not been migrated to schema version 2 yet has no
    ``splits`` table; it is read as having no splits rather than failing every
    page of the app until ``init-db`` is run.
    """
    if not _has_table(conn):
        return pd.DataFrame(columns=list(FETCH_COLUMNS))
    clauses: list[str] = []
    params: list[Any] = []
    if asset_ids is not None:
        if not asset_ids:
            return pd.DataFrame(columns=list(FETCH_COLUMNS))
        clauses.append(f"asset_id IN ({', '.join('?' * len(asset_ids))})")
        params.extend(asset_ids)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        f"SELECT {', '.join(FETCH_COLUMNS)} FROM splits{where} "
        "ORDER BY asset_id, date"
    )
    return pd.read_sql_query(query, conn, params=tuple(params))


def _has_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'splits'"
    ).fetchone()
    return row is not None
