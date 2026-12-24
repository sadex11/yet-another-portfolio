"""Batch insert semantics, atomicity and the read frame."""

import json
import sqlite3

import pytest

from yap.core.db.connection import transaction as write_transaction
from yap.core.models import AssetClass, InsertResult, Transaction, TxType
from yap.core.repositories import transactions

from tests.core.conftest import Seeder


def _row(asset_id: int, external_id: str, **overrides: object) -> Transaction:
    fields: dict[str, object] = {
        "asset_id": asset_id,
        "date": "2026-09-10",
        "type": TxType.BUY,
        "amount": -100.0,
        "currency": "EUR",
        "source": "test",
        "external_id": external_id,
        "quantity": 1.0,
        "price": 100.0,
    }
    fields.update(overrides)
    return Transaction(**fields)  # type: ignore[arg-type]


def test_insert_many_writes_every_row(conn: sqlite3.Connection, seed: Seeder) -> None:
    asset_id = seed.asset()

    result = transactions.insert_many(
        conn, [_row(asset_id, "a"), _row(asset_id, "b"), _row(asset_id, "c")]
    )

    assert result == InsertResult(
        inserted=3, skipped_duplicates=0, duplicate_in_batch=0
    )
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 3


def test_reinserting_the_same_batch_inserts_nothing(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    rows = [_row(asset_id, "a"), _row(asset_id, "b")]
    transactions.insert_many(conn, rows)

    result = transactions.insert_many(conn, rows)

    assert result == InsertResult(
        inserted=0, skipped_duplicates=2, duplicate_in_batch=0
    )


def test_duplicates_inside_the_batch_are_collapsed(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    result = transactions.insert_many(
        conn, [_row(asset_id, "a"), _row(asset_id, "a", amount=-5.0)]
    )

    assert result == InsertResult(
        inserted=1, skipped_duplicates=0, duplicate_in_batch=1
    )
    stored = conn.execute("SELECT amount FROM transactions").fetchone()[0]
    assert stored == pytest.approx(-100.0)  # first occurrence wins


def test_the_same_external_id_from_another_source_is_a_new_row(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    transactions.insert_many(conn, [_row(asset_id, "1")])

    result = transactions.insert_many(conn, [_row(asset_id, "1", source="ibkr")])

    assert result.inserted == 1


def test_extra_is_stored_as_json(conn: sqlite3.Connection, seed: Seeder) -> None:
    asset_id = seed.asset()

    transactions.insert_many(
        conn, [_row(asset_id, "x", extra={"loan_id": "5001", "country": "Lithuania"})]
    )

    raw = conn.execute("SELECT extra FROM transactions").fetchone()[0]
    assert json.loads(raw) == {"loan_id": "5001", "country": "Lithuania"}


def test_a_bad_row_rolls_the_whole_batch_back(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """One transaction: a late unbindable row leaves the table untouched."""
    asset_id = seed.asset()
    rows = [_row(asset_id, str(index)) for index in range(10)]
    rows[7] = _row(asset_id, "7", currency=object())  # type: ignore[arg-type]

    with pytest.raises(sqlite3.ProgrammingError, match="binding parameter"):
        transactions.insert_many(conn, rows)

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    # No lock or half-written state survived the rollback.
    assert transactions.insert_many(conn, rows[:7]).inserted == 7


def test_a_check_violation_rolls_the_whole_batch_back(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    rows = [_row(asset_id, "ok"), _row(asset_id, "bad", amount=100.0)]

    with pytest.raises(sqlite3.IntegrityError):
        transactions.insert_many(conn, rows)

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def test_an_empty_batch_takes_no_write_lock(conn: sqlite3.Connection) -> None:
    result = transactions.insert_many(conn, [])

    assert result == InsertResult(
        inserted=0, skipped_duplicates=0, duplicate_in_batch=0
    )
    assert not conn.in_transaction


def test_in_transaction_lets_the_caller_own_the_transaction(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    with pytest.raises(RuntimeError, match="caller"):
        with write_transaction(conn) as active:
            transactions.insert_many(active, [_row(asset_id, "a")], in_transaction=True)
            raise RuntimeError("caller failed after the insert")

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def test_fetch_joins_the_asset_and_orders_by_date(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD", name="Fund House")
    bond = seed.asset(asset_class=AssetClass.BOND, identifier="S-24 02", currency="CZK")
    seed.tx(asset_id=etf, date="2026-03-02", type=TxType.BUY, amount=100.0)
    seed.tx(asset_id=bond, date="2026-01-02", type=TxType.INTEREST, amount=5.0)
    seed.tx(asset_id=etf, date="2026-02-01", type=TxType.DIVIDEND, amount=2.0)

    frame = transactions.fetch(conn)

    assert list(frame.columns) == list(transactions.FETCH_COLUMNS)
    assert list(frame["date"]) == ["2026-01-02", "2026-02-01", "2026-03-02"]
    assert list(frame["asset_class"]) == ["bond", "etf", "etf"]
    assert frame.loc[frame["type"] == "INTEREST", "identifier"].tolist() == ["S-24 02"]


def test_fetch_filters_by_class_asset_type_and_date_range(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD")
    other = seed.asset(asset_class=AssetClass.ETF, identifier="QRST")
    stock = seed.asset(asset_class=AssetClass.STOCK, identifier="KOMB.PR")
    seed.tx(asset_id=etf, date="2026-01-02", type=TxType.BUY, amount=10.0)
    seed.tx(asset_id=etf, date="2026-06-02", type=TxType.DIVIDEND, amount=1.0)
    seed.tx(asset_id=other, date="2026-06-03", type=TxType.BUY, amount=20.0)
    seed.tx(asset_id=stock, date="2026-06-04", type=TxType.BUY, amount=30.0)

    assert len(transactions.fetch(conn, asset_class=AssetClass.ETF)) == 3
    assert len(transactions.fetch(conn, asset_id=etf)) == 2
    assert len(transactions.fetch(conn, types=[TxType.DIVIDEND])) == 1
    assert transactions.fetch(conn, types=[]).empty  # an explicit empty filter
    assert len(transactions.fetch(conn, since="2026-06-03")) == 2
    assert len(transactions.fetch(conn, until="2026-01-02")) == 1
    assert len(transactions.fetch(conn, since="2026-06-01", until="2026-06-03")) == 2


def test_fetch_on_an_empty_database_still_has_the_columns(
    conn: sqlite3.Connection,
) -> None:
    frame = transactions.fetch(conn)

    assert frame.empty
    assert list(frame.columns) == list(transactions.FETCH_COLUMNS)


def test_last_date_is_scoped_to_class_and_sources(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD")
    seed.tx(asset_id=etf, date="2026-01-02", type=TxType.BUY, amount=1.0, source="ibkr")
    seed.tx(
        asset_id=etf, date="2026-05-02", type=TxType.BUY, amount=1.0, source="broker_x"
    )

    assert transactions.last_date(conn, AssetClass.ETF, ["ibkr"]) == "2026-01-02"
    assert (
        transactions.last_date(conn, AssetClass.ETF, ["ibkr", "broker_x"])
        == "2026-05-02"
    )
    assert transactions.last_date(conn, AssetClass.CRYPTO, ["ibkr"]) is None
    assert transactions.last_date(conn, AssetClass.ETF, []) is None


def test_external_ids_are_scoped_to_one_source(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD")
    seed.tx(
        asset_id=etf,
        date="2026-01-02",
        type=TxType.BUY,
        amount=1.0,
        source="broker_x",
        external_id="broker_x:1",
    )
    seed.tx(
        asset_id=etf,
        date="2026-05-02",
        type=TxType.BUY,
        amount=1.0,
        source="broker_x",
        external_id="broker_x:2",
    )
    # The same id under another source is a different row, and stays invisible.
    seed.tx(
        asset_id=etf,
        date="2026-05-02",
        type=TxType.BUY,
        amount=1.0,
        source="ibkr",
        external_id="broker_x:1",
    )

    assert transactions.external_ids(conn, "broker_x") == {"broker_x:1", "broker_x:2"}
    assert transactions.external_ids(conn, "ibkr") == {"broker_x:1"}
    assert transactions.external_ids(conn, "fund_shop_statement") == set()


def test_max_id_is_zero_until_something_is_written(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    assert transactions.max_id(conn) == 0

    asset_id = seed.asset()
    written = seed.tx(asset_id=asset_id, date="2026-09-10", type=TxType.BUY, amount=1.0)

    assert transactions.max_id(conn) == written
