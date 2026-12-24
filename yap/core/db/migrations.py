"""Forward-only schema migrations.

:func:`ensure_schema` creates the current schema with ``IF NOT EXISTS`` and
stamps every version up to :data:`~yap.core.db.schema.SCHEMA_VERSION` on a
fresh database, so the migrations are no-ops it has already claimed. An older
database gets each missing entry of :data:`MIGRATIONS`, in order, in its own
transaction, exactly once.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from yap.core.db.connection import transaction
from yap.core.db.schema import (
    ASSETS_DDL,
    DOWNLOAD_RUNS_DDL,
    DOWNLOAD_RUNS_INDEX,
    ensure_schema,
)


@dataclass(frozen=True, slots=True)
class Migration:
    """One forward step. ``apply`` runs inside an open write transaction."""

    version: int
    description: str
    apply: Callable[[sqlite3.Connection], None]
    #: Set for a step that rebuilds a table others reference.
    rebuilds: bool = False


def _rebuild(conn: sqlite3.Connection, table: str, ddl: str) -> None:
    """Recreate ``table`` under ``ddl``, keeping its rows (SQLite cannot alter
    a CHECK). The new table is built beside the old one and renamed last, so
    references to ``table`` from other tables keep pointing at it."""
    columns = ", ".join(
        row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    )
    conn.execute(ddl.replace(f"IF NOT EXISTS {table}", f"{table}_new", 1))
    conn.execute(f"INSERT INTO {table}_new ({columns}) SELECT {columns} FROM {table}")
    conn.execute(f"DROP TABLE {table}")
    conn.execute(f"ALTER TABLE {table}_new RENAME TO {table}")


def _open_source_lists(conn: sqlite3.Connection) -> None:
    """Version 7: connectors define download and price sources, not CHECKs."""
    _rebuild(conn, "download_runs", DOWNLOAD_RUNS_DDL)
    conn.execute(DOWNLOAD_RUNS_INDEX)
    _rebuild(conn, "assets", ASSETS_DDL)
    conn.execute("CREATE INDEX IF NOT EXISTS ix_assets_isin ON assets (isin)")


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=7,
        description="open source lists",
        apply=_open_source_lists,
        rebuilds=True,
    ),
)


def current_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied schema version, or 0 for an empty database."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("schema_version",),
    ).fetchone()
    if row is None:
        return 0
    highest = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    return int(highest or 0)


def _check_unique_versions(migrations: tuple[Migration, ...]) -> None:
    """Reject a migration list that would apply two different steps as one version."""
    seen: set[int] = set()
    for migration in migrations:
        if migration.version in seen:
            raise ValueError(
                f"duplicate migration version {migration.version} in MIGRATIONS"
            )
        seen.add(migration.version)


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """Bring ``conn`` up to date; return the versions this call applied.

    Cron and Streamlit can start at the same moment, so a version is claimed by
    the ``INSERT OR IGNORE`` inside the same ``BEGIN IMMEDIATE`` transaction that
    runs its body: whoever loses the race inserts nothing, skips the body and
    returns without an error rather than applying the step twice.
    """
    _check_unique_versions(MIGRATIONS)
    ensure_schema(conn)
    applied: list[int] = []
    for migration in sorted(MIGRATIONS, key=lambda item: item.version):
        if migration.rebuilds:
            # Cannot be changed inside a transaction. With enforcement on,
            # dropping a referenced table fails; the check below replaces it.
            conn.execute("PRAGMA foreign_keys=OFF")
        try:
            with transaction(conn) as active:
                claimed = active.execute(
                    "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
                    (migration.version,),
                )
                if claimed.rowcount == 0:
                    continue
                migration.apply(active)
                if migration.rebuilds:
                    broken = active.execute("PRAGMA foreign_key_check").fetchall()
                    if broken:
                        raise sqlite3.IntegrityError(
                            f"migration {migration.version} broke references"
                        )
        finally:
            if migration.rebuilds:
                conn.execute("PRAGMA foreign_keys=ON")
        applied.append(migration.version)
    return applied
