"""The v1 schema: shape, CHECK constraints, idempotence and the runner."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from yap.core.db.connection import connect
from yap.core.db.migrations import (
    MIGRATIONS,
    Migration,
    apply_migrations,
    current_version,
)
from yap.core.db.schema import (
    DOWNLOAD_RUNS_DDL,
    SCHEMA_VERSION,
    TABLES,
    ensure_schema,
)

#: A hypothetical migration after the real ones.
NEXT = SCHEMA_VERSION + 1


@pytest.fixture
def fresh(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(tmp_path / "schema.db")
    ensure_schema(conn)
    yield conn
    conn.close()


def _asset(conn: sqlite3.Connection, **overrides: object) -> int:
    row: dict[str, object] = {
        "asset_class": "etf",
        "identifier": "WRLD.DE",
        "currency": "EUR",
    }
    row.update(overrides)
    columns = ", ".join(row)
    marks = ", ".join("?" * len(row))
    cursor = conn.execute(
        f"INSERT INTO assets ({columns}) VALUES ({marks})", tuple(row.values())
    )
    return int(cursor.lastrowid or 0)


def test_ensure_schema_creates_every_table_and_index(
    fresh: sqlite3.Connection,
) -> None:
    names = {
        str(row[0])
        for row in fresh.execute("SELECT name FROM sqlite_master").fetchall()
    }

    assert set(TABLES) <= names
    assert {
        "ix_assets_isin",
        "ix_transactions_asset_date",
        "ix_transactions_date",
        "ix_transactions_type",
        "ix_prices_date",
        "ix_sync_runs_job",
    } <= names


def test_ensure_schema_is_idempotent_and_records_every_version(
    fresh: sqlite3.Connection,
) -> None:
    ensure_schema(fresh)
    ensure_schema(fresh)

    versions = [
        int(row[0]) for row in fresh.execute("SELECT version FROM schema_version")
    ]
    assert versions == list(range(1, SCHEMA_VERSION + 1)) == [1, 2, 3, 4, 5, 6, 7]


def test_ensure_schema_refuses_an_sqlite_without_json_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 0))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.37.0")
    conn = connect(tmp_path / "old.db")
    try:
        with pytest.raises(RuntimeError, match="3.38.0 or newer"):
            ensure_schema(conn)

        tables = conn.execute("SELECT name FROM sqlite_master").fetchall()
        assert tables == []
    finally:
        conn.close()


def test_assets_reject_an_unknown_class_and_price_source(
    fresh: sqlite3.Connection,
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        _asset(fresh, asset_class="commodity")
    with pytest.raises(sqlite3.IntegrityError):
        _asset(fresh, identifier="OTHER", price_source="")


def test_assets_are_unique_per_class_and_identifier(
    fresh: sqlite3.Connection,
) -> None:
    _asset(fresh)
    with pytest.raises(sqlite3.IntegrityError):
        _asset(fresh)
    # The same identifier in another class is a different asset.
    assert _asset(fresh, asset_class="stock") > 0


def test_assets_extra_must_be_json(fresh: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        _asset(fresh, identifier="BAD", extra="not json")
    assert _asset(fresh, identifier="OK", extra='{"kind": "mutual"}') > 0


def _insert_tx(conn: sqlite3.Connection, asset_id: int, **overrides: object) -> None:
    row: dict[str, object] = {
        "asset_id": asset_id,
        "date": "2026-09-10",
        "type": "BUY",
        "amount": -100.0,
        "currency": "EUR",
        "source": "test",
        "external_id": "t1",
    }
    row.update(overrides)
    columns = ", ".join(row)
    marks = ", ".join("?" * len(row))
    conn.execute(
        f"INSERT INTO transactions ({columns}) VALUES ({marks})", tuple(row.values())
    )


#: Every type the two amount CHECKs constrain, with an amount of the wrong sign.
WRONG_SIGNED_AMOUNTS = (
    ("BUY", 100.0),
    ("FEE", 1.0),
    ("WITHDRAWAL", 5.0),
    ("SELL", -10.0),
    ("DIVIDEND", -1.0),
    ("INTEREST", -1.0),
    ("DEPOSIT", -20.0),
    ("PRINCIPAL_REPAYMENT", -30.0),
)

#: The same types with a legal amount, plus the two types that keep any sign.
WELL_SIGNED_AMOUNTS = (
    ("BUY", -100.0),
    ("FEE", -1.0),
    ("WITHDRAWAL", -5.0),
    ("SELL", 10.0),
    ("DIVIDEND", 1.0),
    ("INTEREST", 1.0),
    ("DEPOSIT", 20.0),
    ("PRINCIPAL_REPAYMENT", 30.0),
    ("ADJUSTMENT", -0.05),
    ("ADJUSTMENT", 0.05),
    ("UNKNOWN", -7.0),
    ("UNKNOWN", 7.0),
)


@pytest.mark.parametrize(("tx_type", "amount"), WRONG_SIGNED_AMOUNTS)
def test_transactions_reject_an_amount_of_the_wrong_sign(
    fresh: sqlite3.Connection, tx_type: str, amount: float
) -> None:
    asset_id = _asset(fresh)

    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="bad", type=tx_type, amount=amount)


@pytest.mark.parametrize(("tx_type", "amount"), WELL_SIGNED_AMOUNTS)
def test_transactions_accept_an_amount_of_the_right_sign(
    fresh: sqlite3.Connection, tx_type: str, amount: float
) -> None:
    asset_id = _asset(fresh)

    _insert_tx(fresh, asset_id, external_id="ok", type=tx_type, amount=amount)

    stored = fresh.execute("SELECT amount FROM transactions").fetchone()[0]
    assert stored == amount


def test_transactions_reject_a_quantity_of_the_wrong_sign(
    fresh: sqlite3.Connection,
) -> None:
    asset_id = _asset(fresh)

    # A buy adds shares, a sell removes them.
    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="bad-buy", quantity=-1.0)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(
            fresh,
            asset_id,
            external_id="bad-sell",
            type="SELL",
            amount=10.0,
            quantity=1.0,
        )


def test_transactions_accept_a_quantity_of_the_right_sign_or_none(
    fresh: sqlite3.Connection,
) -> None:
    asset_id = _asset(fresh)

    _insert_tx(fresh, asset_id, external_id="no-quantity", quantity=None)
    _insert_tx(fresh, asset_id, external_id="buy", quantity=3.0)
    _insert_tx(
        fresh,
        asset_id,
        external_id="sell",
        type="SELL",
        amount=10.0,
        quantity=-2.0,
    )

    quantities = [
        row[0] for row in fresh.execute("SELECT quantity FROM transactions ORDER BY id")
    ]
    assert quantities == [None, 3.0, -2.0]


def test_transactions_reject_unknown_types_and_bad_dates(
    fresh: sqlite3.Connection,
) -> None:
    asset_id = _asset(fresh)

    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="x", type="REPAYMENT_INTEREST")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="y", date="10.09.2026")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="z", date="2026-09-10 00:00:00")


def test_transactions_are_unique_per_source_and_external_id(
    fresh: sqlite3.Connection,
) -> None:
    asset_id = _asset(fresh)
    _insert_tx(fresh, asset_id, external_id="dup")

    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, asset_id, external_id="dup")
    # Another source with the same external id is a different row.
    _insert_tx(fresh, asset_id, external_id="dup", source="other")


def test_transactions_require_an_existing_asset(fresh: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        _insert_tx(fresh, 999)


def test_prices_are_one_row_per_asset_and_day(fresh: sqlite3.Connection) -> None:
    asset_id = _asset(fresh)
    fresh.execute(
        "INSERT INTO prices (asset_id, date, close, currency, source) "
        "VALUES (?, ?, ?, ?, ?)",
        (asset_id, "2026-09-10", 520.5, "EUR", "yfinance"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO prices (asset_id, date, close, currency, source) "
            "VALUES (?, ?, ?, ?, ?)",
            (asset_id, "2026-09-10", 521.0, "EUR", "yfinance"),
        )


def test_prices_reject_a_date_that_is_not_iso(fresh: sqlite3.Connection) -> None:
    asset_id = _asset(fresh)

    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO prices (asset_id, date, close, currency, source) "
            "VALUES (?, ?, ?, ?, ?)",
            (asset_id, "10.09.2026", 520.5, "EUR", "yfinance"),
        )


def test_fx_rates_reject_a_date_that_is_not_iso(fresh: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO fx_rates (date, quote, rate, source) VALUES (?, ?, ?, ?)",
            ("2026-09-10T00:00:00", "CZK", 25.1, "frankfurter"),
        )


def test_sync_runs_details_must_be_json(fresh: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO sync_runs (job, status, details) VALUES (?, ?, ?)",
            ("fx", "success", "not json"),
        )
    fresh.execute(
        "INSERT INTO sync_runs (job, status, details) VALUES (?, ?, ?)",
        ("fx", "success", '{"rates": 3}'),
    )


def test_fx_rates_are_eur_based_and_positive(fresh: sqlite3.Connection) -> None:
    fresh.execute(
        "INSERT INTO fx_rates (date, quote, rate, source) VALUES (?, ?, ?, ?)",
        ("2026-09-10", "CZK", 25.1, "frankfurter"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO fx_rates (date, quote, rate, source) VALUES (?, ?, ?, ?)",
            ("2026-09-10", "CZK", 0.0, "frankfurter"),
        )
    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO fx_rates (date, base, quote, rate, source) "
            "VALUES (?, ?, ?, ?, ?)",
            ("2026-09-10", "USD", "CZK", 22.0, "frankfurter"),
        )


def test_sync_runs_accept_only_the_four_statuses(fresh: sqlite3.Connection) -> None:
    for status in ("running", "success", "failed", "skipped"):
        fresh.execute(
            "INSERT INTO sync_runs (job, status) VALUES (?, ?)", ("fx", status)
        )

    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute(
            "INSERT INTO sync_runs (job, status) VALUES (?, ?)", ("fx", "partial")
        )


def test_apply_migrations_on_a_fresh_database_applies_nothing(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "runner.db")
    try:
        applied = apply_migrations(conn)

        assert applied == []
        assert current_version(conn) == SCHEMA_VERSION
        assert MIGRATIONS[0].version == 7
        assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 0
    finally:
        conn.close()


def test_apply_migrations_runs_pending_versions_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def bump(conn: sqlite3.Connection) -> None:
        calls.append(NEXT)
        conn.execute("ALTER TABLE assets ADD COLUMN nickname TEXT")

    monkeypatch.setattr(
        "yap.core.db.migrations.MIGRATIONS",
        (*MIGRATIONS, Migration(version=NEXT, description="nickname", apply=bump)),
    )
    conn = connect(tmp_path / "pending.db")
    try:
        assert apply_migrations(conn) == [NEXT]
        assert apply_migrations(conn) == []
        assert calls == [NEXT]
        assert current_version(conn) == NEXT

        columns = {row[1] for row in conn.execute("PRAGMA table_info(assets)")}
        assert "nickname" in columns
    finally:
        conn.close()


def test_apply_migrations_skips_a_version_another_process_already_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def bump(conn: sqlite3.Connection) -> None:  # pragma: no cover - must not run
        calls.append(NEXT)
        conn.execute("ALTER TABLE assets ADD COLUMN nickname TEXT")

    monkeypatch.setattr(
        "yap.core.db.migrations.MIGRATIONS",
        (*MIGRATIONS, Migration(version=NEXT, description="nickname", apply=bump)),
    )
    conn = connect(tmp_path / "concurrent.db")
    try:
        ensure_schema(conn)
        # The other process committed version NEXT between our read and our write.
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (NEXT,))

        assert apply_migrations(conn) == []
        assert calls == []
        assert current_version(conn) == NEXT

        columns = {row[1] for row in conn.execute("PRAGMA table_info(assets)")}
        assert "nickname" not in columns
    finally:
        conn.close()


def test_apply_migrations_rejects_duplicate_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def noop(conn: sqlite3.Connection) -> None:  # pragma: no cover - must not run
        raise AssertionError("a duplicated migration must never run")

    monkeypatch.setattr(
        "yap.core.db.migrations.MIGRATIONS",
        (*MIGRATIONS, Migration(version=7, description="clash", apply=noop)),
    )
    conn = connect(tmp_path / "duplicate.db")
    try:
        with pytest.raises(ValueError, match="duplicate migration version"):
            apply_migrations(conn)
    finally:
        conn.close()


def test_ensure_schema_does_not_stamp_a_database_that_has_versions(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "old.db")
    try:
        conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO schema_version (version) VALUES (1)")

        ensure_schema(conn)

        assert current_version(conn) == 1
    finally:
        conn.close()


def test_migration_drops_the_provider_lists_and_keeps_rows(
    fresh: sqlite3.Connection,
) -> None:
    ensure_schema(fresh)
    # A database from before version 7: a CHECK naming providers, one row.
    fresh.execute("DROP TABLE download_runs")
    fresh.execute(DOWNLOAD_RUNS_DDL.replace("source <> ''", "source IN ('broker_x')"))
    fresh.execute("DELETE FROM schema_version")
    fresh.execute("INSERT INTO schema_version (version) VALUES (5)")
    fresh.execute(
        "INSERT INTO download_runs (source, status) VALUES ('broker_x', 'imported')"
    )

    assert apply_migrations(fresh) == [7]

    fresh.execute(
        "INSERT INTO download_runs (source, status) VALUES ('new_one', 'failed')"
    )
    rows = fresh.execute("SELECT source FROM download_runs ORDER BY id").fetchall()
    assert [row[0] for row in rows] == ["broker_x", "new_one"]
    assert fresh.execute("PRAGMA foreign_key_check").fetchall() == []
