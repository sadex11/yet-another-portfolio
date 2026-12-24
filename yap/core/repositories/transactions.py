"""The ``transactions`` table: the only ledger of cash movements.

A batch is idempotent by ``(source, external_id)`` and atomic: either the whole
batch lands or none of it does. The ``ON CONFLICT ... DO NOTHING`` clause skips
rows that are already there, which is what makes re-importing an export a
no-op. It names the unique index on purpose: a blanket ``INSERT OR IGNORE``
would swallow CHECK, NOT NULL and foreign-key violations as well, so a row that
breaks the sign convention would vanish instead of failing the import.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from typing import Any

import pandas as pd

from yap.core.db.connection import transaction as write_transaction
from yap.core.models import AssetClass, InsertResult, Transaction, TxType

INSERT_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "date",
    "type",
    "quantity",
    "price",
    "amount",
    "currency",
    "source",
    "external_id",
    "extra",
)

FETCH_COLUMNS: tuple[str, ...] = (
    "id",
    "asset_id",
    "asset_class",
    "identifier",
    "name",
    "date",
    "type",
    "quantity",
    "price",
    "amount",
    "currency",
    "source",
    "external_id",
    "extra",
    "imported_at",
)

_INSERT_SQL = (
    f"INSERT INTO transactions ({', '.join(INSERT_COLUMNS)}) "
    f"VALUES ({', '.join('?' * len(INSERT_COLUMNS))}) "
    "ON CONFLICT (source, external_id) DO NOTHING"
)

_SELECT_SQL = """
    SELECT t.id, t.asset_id, a.asset_class, a.identifier, a.name, t.date, t.type,
           t.quantity, t.price, t.amount, t.currency, t.source, t.external_id,
           t.extra, t.imported_at
    FROM transactions AS t
    JOIN assets AS a ON a.id = t.asset_id
"""


def insert_many(
    conn: sqlite3.Connection,
    rows: Sequence[Transaction],
    *,
    in_transaction: bool = False,
) -> InsertResult:
    """Store ``rows``, ignoring the ones already known.

    A row that violates anything other than ``UNIQUE (source, external_id)``
    raises and takes the whole batch with it.

    Set ``in_transaction`` when the caller has already opened a write
    transaction (``ledger.upsert_records`` does, so that the assets it creates
    and the transactions it writes commit together).
    """
    unique = _collapse(rows)
    duplicate_in_batch = len(rows) - len(unique)
    if not unique:
        return InsertResult(
            inserted=0, skipped_duplicates=0, duplicate_in_batch=duplicate_in_batch
        )

    values = [_to_values(row) for row in unique]
    if in_transaction:
        inserted = _execute(conn, values)
    else:
        with write_transaction(conn) as active:
            inserted = _execute(active, values)

    return InsertResult(
        inserted=inserted,
        skipped_duplicates=len(unique) - inserted,
        duplicate_in_batch=duplicate_in_batch,
    )


def fetch(
    conn: sqlite3.Connection,
    asset_class: AssetClass | None = None,
    asset_id: int | None = None,
    types: Sequence[TxType] | None = None,
    since: str | None = None,
    until: str | None = None,
) -> pd.DataFrame:
    """Return the stored transactions joined to their asset, oldest first."""
    clauses: list[str] = []
    params: list[Any] = []
    if asset_class is not None:
        clauses.append("a.asset_class = ?")
        params.append(str(asset_class))
    if asset_id is not None:
        clauses.append("t.asset_id = ?")
        params.append(asset_id)
    if types is not None:
        # An empty type filter matches nothing; "IN ()" is not valid SQLite.
        marks = ", ".join("?" * len(types))
        clauses.append(f"t.type IN ({marks})" if types else "0")
        params.extend(str(item) for item in types)
    if since is not None:
        clauses.append("t.date >= ?")
        params.append(since)
    if until is not None:
        clauses.append("t.date <= ?")
        params.append(until)

    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"{_SELECT_SQL}{where} ORDER BY t.date, t.id"
    # An empty result still carries FETCH_COLUMNS: pandas takes the names from
    # the cursor description, not from the rows.
    return pd.read_sql_query(query, conn, params=tuple(params))


def last_date(
    conn: sqlite3.Connection, asset_class: AssetClass, sources: Sequence[str]
) -> str | None:
    """Return the newest transaction date for a class and set of sources."""
    if not sources:
        return None
    marks = ", ".join("?" * len(sources))
    row = conn.execute(
        "SELECT MAX(t.date) FROM transactions AS t JOIN assets AS a "
        f"ON a.id = t.asset_id WHERE a.asset_class = ? AND t.source IN ({marks})",
        (str(asset_class), *sources),
    ).fetchone()
    value = row[0]
    return str(value) if value is not None else None


def max_id(conn: sqlite3.Connection) -> int:
    """Return the newest transaction id, or ``0`` when there are none.

    The ids are monotonic, so this is the cheapest "has anything been written"
    signal a cache key can ask for.
    """
    return int(conn.execute("SELECT MAX(id) FROM transactions").fetchone()[0] or 0)


def external_ids(conn: sqlite3.Connection, source: str) -> set[str]:
    """Return every ``external_id`` already stored under ``source``.

    An importer asks this to tell a genuinely new row from one it has already
    written, without loading the transactions themselves. The answer is scoped
    to one source because ``UNIQUE (source, external_id)`` is: the same id under
    a different source is a different row.
    """
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT external_id FROM transactions WHERE source = ?", (source,)
        )
    }


def _collapse(rows: Sequence[Transaction]) -> list[Transaction]:
    """Drop repeats of ``(source, external_id)``; the first occurrence wins."""
    seen: set[tuple[str, str]] = set()
    unique: list[Transaction] = []
    for row in rows:
        key = (row.source, row.external_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _to_values(row: Transaction) -> tuple[Any, ...]:
    return (
        row.asset_id,
        row.date,
        str(row.type),
        row.quantity,
        row.price,
        float(row.amount),
        row.currency,
        row.source,
        row.external_id,
        json.dumps(row.extra or {}),
    )


def _execute(conn: sqlite3.Connection, values: Sequence[tuple[Any, ...]]) -> int:
    """Insert every row, returning how many actually landed.

    ``executemany`` reports ``rowcount`` for the whole batch, but a
    ``DO NOTHING`` conflict makes that unreliable across SQLite versions;
    ``total_changes`` counts only the rows the database really wrote.
    """
    before = conn.total_changes
    conn.executemany(_INSERT_SQL, values)
    return conn.total_changes - before
