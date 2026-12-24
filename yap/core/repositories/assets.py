"""The ``assets`` table: one row per tradable thing, created once.

Writing is keep-existing, spelled as a conflict on the identity index exactly
as ``prices`` and ``transactions`` spell theirs: a blanket ``INSERT OR IGNORE``
would skip the same rows but also swallow CHECK, NOT NULL and foreign-key
violations, so a malformed asset would vanish instead of failing the batch.

``get_or_create`` is deliberately write-once. Importers see partial identities
(a broker export knows the ticker but not the ISIN), so letting a later, poorer
record overwrite a richer one would silently degrade the data. Use
:func:`update_fields` to change something on purpose.

Every function here expects a connection from
:func:`yap.core.db.connection.connect`: rows are read by column name, so
the connection must carry the :class:`sqlite3.Row` factory.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pandas as pd

from yap.core.models import Asset, AssetClass, NewAsset, PriceSource

COLUMNS: tuple[str, ...] = (
    "id",
    "asset_class",
    "identifier",
    "isin",
    "name",
    "currency",
    "price_source",
    "source_ref",
    "extra",
    "created_at",
)

#: Fields :func:`update_fields` may change. Identity columns are not here.
UPDATABLE_FIELDS: frozenset[str] = frozenset(
    {"isin", "name", "currency", "price_source", "source_ref", "extra"}
)

_SELECT = f"SELECT {', '.join(COLUMNS)} FROM assets"
_ORDER = " ORDER BY asset_class, identifier"


def get_or_create(conn: sqlite3.Connection, new: NewAsset) -> int:
    """Return the id of ``new``, inserting it when it is not there yet.

    Insert-then-look-up is the race-safe order: a writer that loses the insert
    to a concurrent one is merely ignored, and the look-up then returns the one
    row the unique index allows. The reverse order would have to handle the
    ``IntegrityError`` of losing that race.

    Raises:
        sqlite3.IntegrityError: the row breaks a constraint other than the
            unique identity — an asset class the schema does not know, a null
            currency. The conflict clause names the identity index on purpose,
            so only *that* collision is ignored.
    """
    _insert_new(conn, new)
    asset_id = _lookup_id(conn, str(new.asset_class), new.identifier)
    if asset_id is None:
        # The insert either landed or lost the identity race to a row that is
        # still there, so the only way here is a concurrent delete.
        raise RuntimeError(
            f"asset {new.asset_class}/{new.identifier} was written and then "
            f"vanished; another writer deleted it mid-transaction"
        )
    return asset_id


def _insert_new(conn: sqlite3.Connection, new: NewAsset) -> None:
    """Insert ``new``, doing nothing if its identity is already taken.

    The conflict target is the identity index, never a blanket
    ``INSERT OR IGNORE``: that form also swallows NOT NULL and CHECK
    violations, so an asset that is simply invalid would disappear looking
    exactly like a lost race.
    """
    conn.execute(
        "INSERT INTO assets (asset_class, identifier, isin, name, "
        "currency, price_source, source_ref, extra) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (asset_class, identifier) DO NOTHING",
        (
            str(new.asset_class),
            new.identifier,
            new.isin,
            new.name,
            new.currency,
            str(new.price_source),
            new.source_ref,
            json.dumps(new.extra or {}),
        ),
    )


def _lookup_id(
    conn: sqlite3.Connection, asset_class: str, identifier: str
) -> int | None:
    """Return the id stored for one identity, or ``None`` when there is none."""
    row = conn.execute(
        "SELECT id FROM assets WHERE asset_class = ? AND identifier = ?",
        (asset_class, identifier),
    ).fetchone()
    return None if row is None else int(row["id"])


def list_assets(
    conn: sqlite3.Connection, asset_class: AssetClass | None = None
) -> list[Asset]:
    """Return the stored assets as dataclasses, ``extra`` already parsed."""
    query, params = _query(asset_class)
    return [_to_asset(row) for row in conn.execute(query, params).fetchall()]


def fetch(
    conn: sqlite3.Connection, asset_class: AssetClass | None = None
) -> pd.DataFrame:
    """Return the stored assets as a frame; ``extra`` stays a JSON string."""
    query, params = _query(asset_class)
    return pd.read_sql_query(query, conn, params=params)


def update_fields(conn: sqlite3.Connection, asset_id: int, **fields: Any) -> None:
    """Change the named non-identity fields of one asset.

    Raises :class:`ValueError` for a field that is not updatable and
    :class:`LookupError` for an ``asset_id`` that does not exist, so a typo in
    an enrichment job fails where it happens instead of quietly writing nothing.
    """
    unknown = sorted(set(fields) - UPDATABLE_FIELDS)
    if unknown:
        raise ValueError(
            f"Cannot update {', '.join(unknown)}; "
            f"updatable fields are {', '.join(sorted(UPDATABLE_FIELDS))}"
        )
    if not fields:
        return
    # Only names that survived the UPDATABLE_FIELDS check reach the SQL text.
    assignments = ", ".join(f"{name} = ?" for name in fields)
    values = [_bind(value) for value in fields.values()]
    cursor = conn.execute(
        f"UPDATE assets SET {assignments} WHERE id = ?", (*values, asset_id)
    )
    if cursor.rowcount == 0:
        raise LookupError(f"no asset with id {asset_id}")


def _query(asset_class: AssetClass | None) -> tuple[str, tuple[str, ...]]:
    if asset_class is None:
        return _SELECT + _ORDER, ()
    return _SELECT + " WHERE asset_class = ?" + _ORDER, (str(asset_class),)


def _bind(value: Any) -> Any:
    if isinstance(value, dict):
        return json.dumps(value)
    if isinstance(value, (AssetClass, PriceSource)):
        return str(value)
    return value


def _to_asset(row: sqlite3.Row) -> Asset:
    return Asset(
        id=int(row["id"]),
        asset_class=AssetClass(row["asset_class"]),
        identifier=str(row["identifier"]),
        currency=str(row["currency"]),
        isin=row["isin"],
        name=row["name"],
        price_source=PriceSource(row["price_source"]),
        source_ref=row["source_ref"],
        extra=json.loads(row["extra"] or "{}"),
        created_at=str(row["created_at"]),
    )
