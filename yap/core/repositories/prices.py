"""The ``prices`` table: one daily close per asset.

``close`` is a unit price for priced assets and a total value for snapshot
assets (snapshot funds, an exchange's fiat balance). ``replace_from`` exists
because a provider may revise the tail of a history: the sync job re-fetches a
window and replaces it wholesale instead of merging point by point.

Writing is therefore two-path. Without ``replace_from`` a point that lands on a
day already stored is dropped: an incremental fetch must not silently rewrite
history it was not asked to revise. With ``replace_from`` the window is
replaced, and only the window -- a point dated before it is still treated as
keep-existing. ``replace_until`` closes the window at the top: a caller that
wants to overwrite one specific day passes that day as both
``replace_from`` and ``replace_until``, and keeps whatever is stored after it.

Every date bound here is inclusive: ``replace_from`` and ``since`` mean "on or
after that day", ``replace_until`` and ``as_of`` mean "on or before it".
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

import pandas as pd

from yap.core.db.connection import transaction as write_transaction
from yap.core.models import Coverage, PricePoint

FETCH_COLUMNS: tuple[str, ...] = ("asset_id", "date", "close", "currency", "source")

# Keep-existing is spelled as a conflict on the primary key on purpose. A
# blanket "INSERT OR IGNORE" would skip the same rows but also swallow CHECK,
# NOT NULL and foreign-key violations, so a malformed point would vanish
# instead of failing the batch.
_INSERT_SQL = """
    INSERT INTO prices (asset_id, date, close, currency, source)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT (asset_id, date) DO NOTHING
"""


def upsert_many(
    conn: sqlite3.Connection,
    points: Sequence[PricePoint],
    replace_from: str | None = None,
    replace_until: str | None = None,
    *,
    in_transaction: bool = False,
) -> int:
    """Write ``points``; return how many rows the database actually wrote.

    A point whose ``(asset_id, date)`` is already stored is skipped, unless
    ``replace_from`` is given and the point is on or after it: the rows from
    that date onwards are deleted first -- for the assets that appear in
    ``points``, so a re-sent window that now holds fewer days shrinks -- and
    then written afresh. Points dated before ``replace_from``, and every other
    asset, leave the stored rows alone.

    ``replace_until`` bounds that window at the top, inclusive. Without it the
    window runs to the end of the history, which is what a provider re-fetching
    its tail means; a caller revising one day it already has -- a corrected
    snapshot -- passes the same day as both bounds so that the days after it
    survive.

    The delete and the writes share one transaction, so a batch that violates a
    constraint leaves the stored window exactly as it was. Set
    ``in_transaction`` when the caller has already opened one and wants this
    write to commit, or roll back, with the rest of it. Skipped rows are not
    counted; deletes are not counted either.

    Raises:
        ValueError: ``replace_until`` without ``replace_from``. A window with
            only an upper bound would delete history the caller never named.
    """
    if replace_until is not None and replace_from is None:
        raise ValueError("replace_until needs a replace_from to bound")

    unique = _collapse(points)
    if not unique:
        return 0

    values = [_to_values(point) for point in unique]
    asset_ids = sorted({point.asset_id for point in unique})

    if in_transaction:
        return _replace_and_write(conn, values, asset_ids, replace_from, replace_until)
    with write_transaction(conn) as active:
        return _replace_and_write(
            active, values, asset_ids, replace_from, replace_until
        )


def _replace_and_write(
    conn: sqlite3.Connection,
    values: Sequence[tuple[Any, ...]],
    asset_ids: Sequence[int],
    replace_from: str | None,
    replace_until: str | None,
) -> int:
    """Clear the replace window, if any, then write ``values``."""
    if replace_from is not None:
        marks = ", ".join("?" * len(asset_ids))
        clauses = [f"date >= ? AND asset_id IN ({marks})"]
        params: list[Any] = [replace_from, *asset_ids]
        if replace_until is not None:
            clauses.append("date <= ?")
            params.append(replace_until)
        conn.execute(f"DELETE FROM prices WHERE {' AND '.join(clauses)}", tuple(params))
    # One statement covers both paths: the delete cleared the window, so a
    # point inside it lands, while a point before it still meets the row
    # that is already there and is skipped.
    #
    # Counting starts after the delete so the return value is rows written,
    # not rows touched. ``executemany`` reports a rowcount for the whole
    # batch, but a DO NOTHING conflict makes that unreliable across SQLite
    # versions; ``total_changes`` counts only the rows really written.
    before = conn.total_changes
    conn.executemany(_INSERT_SQL, values)
    return conn.total_changes - before


def coverage(conn: sqlite3.Connection, asset_id: int) -> Coverage:
    """Return the first and last day this asset has a close for."""
    row = conn.execute(
        "SELECT MIN(date), MAX(date) FROM prices WHERE asset_id = ?", (asset_id,)
    ).fetchone()
    first, last = row[0], row[1]
    return Coverage(
        first=str(first) if first is not None else None,
        last=str(last) if last is not None else None,
    )


def newest_date(conn: sqlite3.Connection) -> str | None:
    """Return the newest day any asset has a close for, or ``None`` when empty.

    This is the last day the app has real market data for, whatever the
    calendar says. Callers anchor a 1D card on it rather than on "today", and
    the freshness check measures against it.
    """
    row = conn.execute("SELECT MAX(date) FROM prices").fetchone()
    return None if row[0] is None else str(row[0])


def newest_fetched_at(conn: sqlite3.Connection) -> str | None:
    """Return the newest ``fetched_at`` stamp, or ``None`` when the table is empty.

    A revised close replaces a row rather than adding one, so a count alone
    would not move; this stamp is rewritten on every write and does.
    """
    row = conn.execute("SELECT MAX(fetched_at) FROM prices").fetchone()
    return None if row[0] is None else str(row[0])


def count(conn: sqlite3.Connection) -> int:
    """Return how many closes are stored."""
    return int(conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] or 0)


def fetch(
    conn: sqlite3.Connection,
    asset_ids: Sequence[int] | None = None,
    since: str | None = None,
) -> pd.DataFrame:
    """Return closes ordered by asset then date.

    ``since`` is inclusive; an empty ``asset_ids`` asks for nothing and gets an
    empty frame.
    """
    clauses, params = _asset_filter(asset_ids)
    if since is not None:
        clauses.append("date >= ?")
        params.append(since)
    query = (
        f"SELECT {', '.join(FETCH_COLUMNS)} FROM prices{_where(clauses)} "
        "ORDER BY asset_id, date"
    )
    # An empty result still carries FETCH_COLUMNS: pandas takes the names from
    # the cursor description, not from the rows.
    return pd.read_sql_query(query, conn, params=tuple(params))


def latest(
    conn: sqlite3.Connection,
    asset_ids: Sequence[int] | None = None,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Return the newest close per asset on or before ``as_of`` (inclusive)."""
    clauses, params = _asset_filter(asset_ids)
    if as_of is not None:
        clauses.append("date <= ?")
        params.append(as_of)
    query = f"""
        SELECT {', '.join(FETCH_COLUMNS)} FROM (
            SELECT {', '.join(FETCH_COLUMNS)},
                   ROW_NUMBER() OVER (PARTITION BY asset_id ORDER BY date DESC) AS rn
            FROM prices{_where(clauses)}
        ) WHERE rn = 1 ORDER BY asset_id
    """
    return pd.read_sql_query(query, conn, params=tuple(params))


def _asset_filter(asset_ids: Sequence[int] | None) -> tuple[list[str], list[Any]]:
    """Return the ``asset_id`` clause and its parameters, if any."""
    if asset_ids is None:
        return [], []
    if not asset_ids:
        # An empty asset filter matches nothing; "IN ()" is not valid SQLite.
        return ["0"], []
    marks = ", ".join("?" * len(asset_ids))
    return [f"asset_id IN ({marks})"], list(asset_ids)


def _where(clauses: Sequence[str]) -> str:
    return f" WHERE {' AND '.join(clauses)}" if clauses else ""


def _collapse(points: Sequence[PricePoint]) -> list[PricePoint]:
    """Keep the last point per ``(asset_id, date)``; a later fetch wins."""
    latest_points: dict[tuple[int, str], PricePoint] = {}
    for point in points:
        latest_points[(point.asset_id, point.date)] = point
    return list(latest_points.values())


def _to_values(point: PricePoint) -> tuple[Any, ...]:
    return (
        point.asset_id,
        point.date,
        float(point.close),
        point.currency,
        point.source,
    )
