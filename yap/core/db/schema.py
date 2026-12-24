"""The current schema. Dates are TEXT ``YYYY-MM-DD``; money is REAL.

The CHECK constraints mirror ``core/models.py``: an amount that breaks the sign
convention cannot be written, whichever code path produced it.
"""

from __future__ import annotations

import sqlite3

from yap.core.db.connection import require_sqlite, transaction

SCHEMA_VERSION = 7

TABLES: tuple[str, ...] = (
    "assets",
    "transactions",
    "prices",
    "fx_rates",
    "sync_runs",
    "splits",
    "download_runs",
    "schema_version",
)

#: Version 2. ``ratio`` is new units per old unit: a 1:80 split is 80, a 10:1
#: reverse split 0.1. ``date`` is the ex-date, the first day the asset trades
#: in the new units, so a trade dated on it is already in new units.
SPLITS_DDL = """
    CREATE TABLE IF NOT EXISTS splits (
        asset_id   INTEGER NOT NULL REFERENCES assets (id),
        date       TEXT NOT NULL CHECK (date LIKE '____-__-__'),
        ratio      REAL NOT NULL CHECK (ratio > 0 AND ratio <> 1),
        source     TEXT NOT NULL,
        note       TEXT,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (asset_id, date)
    )
"""

#: One row per statement download the app started: the browser run that fetched
#: the file, the dry-run import that followed, and whether the user then
#: imported it. Kept apart from ``sync_runs`` so a site that logged the user out
#: cannot turn the sync badge red. ``source`` is a connector name.
DOWNLOAD_RUNS_DDL = """
    CREATE TABLE IF NOT EXISTS download_runs (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        source      TEXT NOT NULL CHECK (source <> ''),
        started_at  TEXT NOT NULL DEFAULT (datetime('now')),
        finished_at TEXT,
        status      TEXT NOT NULL CHECK (status IN
                    ('running','downloaded','login_required','failed','imported')),
        date_from   TEXT CHECK (date_from IS NULL OR date_from LIKE '____-__-__'),
        date_to     TEXT CHECK (date_to IS NULL OR date_to LIKE '____-__-__'),
        file_path   TEXT,
        preview     TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(preview)),
        error       TEXT
    )
"""

DOWNLOAD_RUNS_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_download_runs_source ON download_runs (source, id)"
)

ASSETS_DDL = """
CREATE TABLE IF NOT EXISTS assets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_class  TEXT NOT NULL
                 CHECK (asset_class IN
                        ('etf','stock','crypto','bond','fund','p2p')),
    identifier   TEXT NOT NULL,
    isin         TEXT,
    name         TEXT,
    currency     TEXT NOT NULL,
    price_source TEXT NOT NULL DEFAULT 'none'
                 CHECK (price_source <> ''),
    source_ref   TEXT,
    extra        TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(extra)),
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (asset_class, identifier)
)
"""

DDL: tuple[str, ...] = (
    ASSETS_DDL,
    "CREATE INDEX IF NOT EXISTS ix_assets_isin ON assets (isin)",
    """
    CREATE TABLE IF NOT EXISTS transactions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id    INTEGER NOT NULL REFERENCES assets (id),
        date        TEXT NOT NULL CHECK (date LIKE '____-__-__'),
        type        TEXT NOT NULL
                    CHECK (type IN ('BUY','SELL','DIVIDEND','INTEREST','FEE',
                                    'DEPOSIT','WITHDRAWAL','PRINCIPAL_REPAYMENT',
                                    'ADJUSTMENT','UNKNOWN')),
        quantity    REAL,
        price       REAL,
        amount      REAL NOT NULL,
        currency    TEXT NOT NULL,
        source      TEXT NOT NULL,
        external_id TEXT NOT NULL,
        extra       TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(extra)),
        imported_at TEXT NOT NULL DEFAULT (datetime('now')),
        UNIQUE (source, external_id),
        CHECK (type NOT IN ('BUY','FEE','WITHDRAWAL') OR amount <= 0),
        CHECK (type NOT IN ('SELL','DIVIDEND','INTEREST','DEPOSIT',
                            'PRINCIPAL_REPAYMENT') OR amount >= 0),
        CHECK (type <> 'BUY' OR quantity IS NULL OR quantity >= 0),
        CHECK (type <> 'SELL' OR quantity IS NULL OR quantity <= 0)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_transactions_asset_date "
    "ON transactions (asset_id, date)",
    "CREATE INDEX IF NOT EXISTS ix_transactions_date ON transactions (date)",
    "CREATE INDEX IF NOT EXISTS ix_transactions_type ON transactions (type)",
    """
    CREATE TABLE IF NOT EXISTS prices (
        asset_id   INTEGER NOT NULL REFERENCES assets (id),
        date       TEXT NOT NULL CHECK (date LIKE '____-__-__'),
        close      REAL NOT NULL,
        currency   TEXT NOT NULL,
        source     TEXT NOT NULL,
        fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (asset_id, date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_prices_date ON prices (date)",
    """
    CREATE TABLE IF NOT EXISTS fx_rates (
        date   TEXT NOT NULL CHECK (date LIKE '____-__-__'),
        base   TEXT NOT NULL DEFAULT 'EUR' CHECK (base = 'EUR'),
        quote  TEXT NOT NULL,
        rate   REAL NOT NULL CHECK (rate > 0),
        source TEXT NOT NULL,
        PRIMARY KEY (date, base, quote)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sync_runs (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        job          TEXT NOT NULL,
        started_at   TEXT NOT NULL DEFAULT (datetime('now')),
        finished_at  TEXT,
        status       TEXT NOT NULL
                     CHECK (status IN ('running','success','failed','skipped')),
        rows_written INTEGER NOT NULL DEFAULT 0,
        details      TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(details))
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_sync_runs_job ON sync_runs (job, id)",
    SPLITS_DDL,
    DOWNLOAD_RUNS_DDL,
    DOWNLOAD_RUNS_INDEX,
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version    INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL DEFAULT (datetime('now'))
    )
    """,
)


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the current tables and indexes if they are missing (idempotent).

    A fresh database is stamped with every version up to :data:`SCHEMA_VERSION`, so
    the migrations up to it are claimed and skipped; each of them is written to
    be a no-op on a schema this function already created.

    A database that already has versions is *not* stamped: a migration that
    changes an existing table (a CHECK, say) must still run its body there,
    which ``CREATE TABLE IF NOT EXISTS`` alone would silently skip.
    """
    # Fail with the clear message before SQLite trips over json_valid() itself.
    require_sqlite(conn)
    with transaction(conn) as active:
        versioned = active.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'"
        ).fetchone() is not None and (
            active.execute("SELECT 1 FROM schema_version LIMIT 1").fetchone()
            is not None
        )
        for statement in DDL:
            active.execute(statement)
        if versioned:
            return
        # A fresh database: every version up to the current one, since this
        # DDL already is what each of those migrations would have produced.
        active.executemany(
            "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
            [(version,) for version in range(1, SCHEMA_VERSION + 1)],
        )
