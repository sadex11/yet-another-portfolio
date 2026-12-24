"""The ``fx_rates`` table: ECB-style daily rates, always quoted against EUR.

Storing one base keeps the read path a single pivot: any currency pair is a
ratio of two columns (X to Y is ``amount / rate(EUR->X) * rate(EUR->Y)``).
Nothing is pre-converted at write time.

Writing is latest-fetch-wins. The sync job re-fetches a trailing window on
every run, and a rate provider may revise a published day, so a day that comes
back with a new rate or from a different provider overwrites the stored one.
That is the opposite of the ``prices`` repository, where an incremental fetch
keeps what is already stored: an FX day is a single authoritative number, not
one of several competing sources.

The rows-written count follows from that. ``prices.upsert_many`` returns the
rows it added, so a re-fetch of days already stored returns 0; here every day
in the batch is written, unchanged or not, so the count is the size of the
collapsed batch and a no-op re-fetch still reports its whole window.

``since`` is inclusive: "on or after that day".
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

import pandas as pd

from yap.core.db.connection import transaction as write_transaction
from yap.core.models import BASE_CURRENCY, Coverage, FxRate

__all__ = [
    "BASE_CURRENCY",
    "FETCH_COLUMNS",
    "count",
    "coverage",
    "fetch",
    "quotes",
    "upsert_many",
]

FETCH_COLUMNS: tuple[str, ...] = ("date", "base", "quote", "rate", "source")

# Latest-fetch-wins is spelled as a conflict on the primary key on purpose. A
# blanket "INSERT OR REPLACE" would overwrite the same rows but also delete and
# re-insert them, firing foreign keys and losing the CHECK failure of a
# malformed rate behind a silent replace.
_UPSERT_SQL = """
    INSERT INTO fx_rates (date, base, quote, rate, source)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT (date, base, quote) DO UPDATE SET
        rate = excluded.rate,
        source = excluded.source
"""


def upsert_many(conn: sqlite3.Connection, rates: Sequence[FxRate]) -> int:
    """Write ``rates``; return how many rows the database wrote.

    A rate whose ``(date, base, quote)`` is already stored is overwritten --
    the latest fetch wins -- and duplicates inside one batch collapse to the
    last one given. The whole batch shares one transaction, so a rate that
    violates a constraint leaves every stored rate exactly as it was.

    Every row given is written, so the count is the size of the batch after
    collapsing duplicates: re-fetching a window of days that are all stored
    already and unchanged still returns that window's length, never 0. A
    caller reporting ``sync_runs.rows_written`` is reporting days refreshed,
    not days that changed.
    """
    unique = _collapse(rates)
    if not unique:
        return 0

    values = [_to_values(rate) for rate in unique]

    with write_transaction(conn) as active:
        # ``executemany`` reports a rowcount for the whole batch, which an
        # upsert makes unreliable across SQLite versions; ``total_changes``
        # counts the rows really written.
        before = active.total_changes
        active.executemany(_UPSERT_SQL, values)
        written = active.total_changes - before
    return written


def coverage(conn: sqlite3.Connection, quote: str) -> Coverage:
    """Return the first and last day a rate exists for ``quote``."""
    row = conn.execute(
        "SELECT MIN(date), MAX(date) FROM fx_rates WHERE base = ? AND quote = ?",
        (BASE_CURRENCY, quote),
    ).fetchone()
    first, last = row[0], row[1]
    return Coverage(
        first=str(first) if first is not None else None,
        last=str(last) if last is not None else None,
    )


def fetch(
    conn: sqlite3.Connection,
    since: str | None = None,
    quotes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return rates ordered by date then quote.

    ``since`` is inclusive; an empty ``quotes`` asks for nothing and gets an
    empty frame.
    """
    clauses, params = _quote_filter(quotes)
    if since is not None:
        clauses.append("date >= ?")
        params.append(since)
    query = (
        f"SELECT {', '.join(FETCH_COLUMNS)} FROM fx_rates{_where(clauses)} "
        "ORDER BY date, quote"
    )
    # An empty result still carries FETCH_COLUMNS: pandas takes the names from
    # the cursor description, not from the rows.
    return pd.read_sql_query(query, conn, params=tuple(params))


def count(conn: sqlite3.Connection) -> int:
    """Return how many daily rates are stored, across every quote."""
    return int(conn.execute("SELECT COUNT(*) FROM fx_rates").fetchone()[0] or 0)


def quotes(conn: sqlite3.Connection) -> list[str]:
    """Return every currency that has at least one stored rate."""
    return [
        str(row[0])
        for row in conn.execute(
            "SELECT DISTINCT quote FROM fx_rates WHERE base = ? ORDER BY quote",
            (BASE_CURRENCY,),
        )
    ]


def _quote_filter(wanted: Sequence[str] | None) -> tuple[list[str], list[Any]]:
    """Return the ``quote`` clause and its parameters, if any."""
    if wanted is None:
        return [], []
    if not wanted:
        # An empty quote filter matches nothing; "IN ()" is not valid SQLite.
        return ["0"], []
    marks = ", ".join("?" * len(wanted))
    return [f"quote IN ({marks})"], list(wanted)


def _where(clauses: Sequence[str]) -> str:
    return f" WHERE {' AND '.join(clauses)}" if clauses else ""


def _collapse(rates: Sequence[FxRate]) -> list[FxRate]:
    """Keep the last rate per ``(date, base, quote)``; a later fetch wins."""
    latest: dict[tuple[str, str, str], FxRate] = {}
    for rate in rates:
        latest[(rate.date, rate.base, rate.quote)] = rate
    return list(latest.values())


def _to_values(rate: FxRate) -> tuple[Any, ...]:
    return (rate.date, rate.base, rate.quote, float(rate.rate), rate.source)
