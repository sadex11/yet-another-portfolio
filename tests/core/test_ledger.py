"""The single write path: records in, assets and transactions out."""

import json
import sqlite3

import pytest

from yap.core import ledger
from yap.core.metrics import fx_matrix
from yap.core.models import (
    BASE_CURRENCY,
    AssetClass,
    InsertResult,
    LedgerRecord,
    NewAsset,
    PriceSource,
    TxType,
)
from yap.core.parsers.p2p import P2PTransaction
from yap.core.repositories import fx as fx_repo

PLATFORM = "Lender A"


def _record(external_id: str, **overrides: object) -> LedgerRecord:
    fields: dict[str, object] = {
        "asset": NewAsset(
            asset_class=AssetClass.ETF,
            identifier="WRLD.DE",
            currency="EUR",
            price_source=PriceSource.YFINANCE,
        ),
        "date": "2026-03-02",
        "type": TxType.BUY,
        "amount": 1040.8,
        "currency": "EUR",
        "external_id": external_id,
        "quantity": 2.0,
        "price": 520.4,
    }
    fields.update(overrides)
    return LedgerRecord(**fields)  # type: ignore[arg-type]


def test_upsert_records_creates_the_asset_once_and_normalises_signs(
    conn: sqlite3.Connection,
) -> None:
    result = ledger.upsert_records(
        conn,
        [
            _record("a"),
            _record("b", type=TxType.DIVIDEND, amount=-12.5, quantity=None, price=None),
        ],
        source="ibkr",
    )

    assert result == InsertResult(
        inserted=2, skipped_duplicates=0, duplicate_in_batch=0
    )
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
    amounts = {
        row["type"]: row["amount"]
        for row in conn.execute("SELECT type, amount FROM transactions")
    }
    assert amounts["BUY"] == pytest.approx(-1040.8)
    assert amounts["DIVIDEND"] == pytest.approx(12.5)
    assert (
        conn.execute("SELECT source FROM transactions LIMIT 1").fetchone()[0] == "ibkr"
    )


def test_upsert_records_normalises_the_quantity_sign(
    conn: sqlite3.Connection,
) -> None:
    """The schema wants a positive BUY quantity and a negative SELL one."""
    ledger.upsert_records(
        conn,
        [
            _record("a", quantity=-3.0),
            _record("b", type=TxType.SELL, quantity=2.0),
        ],
        source="ibkr",
    )

    quantities = {
        row["type"]: row["quantity"]
        for row in conn.execute("SELECT type, quantity FROM transactions")
    }
    assert quantities["BUY"] == pytest.approx(3.0)
    assert quantities["SELL"] == pytest.approx(-2.0)


def test_upsert_records_is_idempotent(conn: sqlite3.Connection) -> None:
    records = [_record("a"), _record("b", date="2026-03-03")]
    ledger.upsert_records(conn, records, source="ibkr")

    again = ledger.upsert_records(conn, records, source="ibkr")

    assert again == InsertResult(inserted=0, skipped_duplicates=2, duplicate_in_batch=0)
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 2


def test_a_failed_batch_leaves_neither_transactions_nor_new_assets(
    conn: sqlite3.Connection,
) -> None:
    """Assets and transactions commit together."""
    good = _record("a")
    broken = _record("b", currency=object())

    with pytest.raises(sqlite3.ProgrammingError):
        ledger.upsert_records(conn, [good, broken], source="ibkr")

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 0


def test_an_empty_batch_writes_nothing(conn: sqlite3.Connection) -> None:
    assert ledger.upsert_records(conn, [], source="ibkr") == InsertResult(0, 0, 0)
    assert not conn.in_transaction


def test_extra_survives_as_json(conn: sqlite3.Connection) -> None:
    ledger.upsert_records(
        conn, [_record("a", extra={"ts": 1789977600000})], source="coinmate"
    )

    raw = conn.execute("SELECT extra FROM transactions").fetchone()[0]
    assert json.loads(raw) == {"ts": 1789977600000}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("INVESTMENT", TxType.BUY),
        ("REPAYMENT_PRINCIPAL", TxType.PRINCIPAL_REPAYMENT),
        ("BUYBACK_PRINCIPAL", TxType.PRINCIPAL_REPAYMENT),
        ("REPAYMENT_INTEREST", TxType.INTEREST),
        ("BUYBACK_INTEREST", TxType.INTEREST),
        ("LATE_PAYMENT_FEE", TxType.INTEREST),
        ("SECONDARY_MARKET_PENALTY", TxType.INTEREST),
        ("INVESTMENT_PURCHASE_DIFF", TxType.ADJUSTMENT),
        ("DEPOSIT", TxType.DEPOSIT),
        ("WITHDRAWAL", TxType.WITHDRAWAL),
        ("  deposit  ", TxType.DEPOSIT),
        ("SOMETHING_NEW", TxType.UNKNOWN),
        ("", TxType.UNKNOWN),
    ],
)
def test_map_p2p_type(raw: str, expected: TxType) -> None:
    assert ledger.map_p2p_type(raw) is expected


def test_p2p_records_build_one_platform_asset_with_raw_details() -> None:
    txs = [
        P2PTransaction(
            external_id="100001",
            date="2026-09-10",
            tx_type="INVESTMENT",
            amount=-22.0,
            currency="EUR",
            loan_id="5001",
            country="Lithuania",
            loan_status="CURRENT",
        ),
        P2PTransaction(
            external_id="100002",
            date="2026-09-10",
            tx_type="DEPOSIT",
            amount=100.0,
            currency="EUR",
            loan_id=None,
            country=None,
            loan_status=None,
        ),
    ]

    records = ledger.p2p_records(txs, PLATFORM)

    assert {record.asset.identifier for record in records} == {PLATFORM}
    first = records[0]
    assert first.asset.asset_class is AssetClass.P2P
    assert first.asset.currency == "EUR"
    assert first.asset.price_source is PriceSource.NONE
    assert first.type is TxType.BUY
    assert first.external_id == "Lender A:100001"
    assert first.quantity is None
    assert first.extra == {
        "raw_type": "INVESTMENT",
        "loan_id": "5001",
        "country": "Lithuania",
        "loan_status": "CURRENT",
    }
    assert records[1].type is TxType.DEPOSIT


def test_p2p_records_of_an_empty_export() -> None:
    assert ledger.p2p_records([], PLATFORM) == []


def _one_record() -> LedgerRecord:
    return LedgerRecord(
        asset=NewAsset(
            asset_class=AssetClass.ETF, identifier="WRLD.DE", currency="EUR"
        ),
        date="2026-09-10",
        type=TxType.BUY,
        amount=100.0,
        currency="EUR",
        external_id="held:1",
        quantity=1.0,
    )


def test_in_transaction_joins_the_callers_own_write(conn: sqlite3.Connection) -> None:
    """A caller holding BEGIN IMMEDIATE comes through this door, not around it."""
    conn.execute("BEGIN IMMEDIATE")

    result = ledger.upsert_records(
        conn, [_one_record()], source="held", in_transaction=True
    )

    assert result.inserted == 1
    conn.execute("ROLLBACK")
    # Rolled back with the caller's work: neither the asset nor the row is left.
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 0


def test_in_transaction_commits_with_the_caller(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")
    ledger.upsert_records(conn, [_one_record()], source="held", in_transaction=True)
    conn.execute("COMMIT")

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1


def test_the_p2p_asset_currency_is_the_fx_base(conn: sqlite3.Connection) -> None:
    """One definition of EUR: the rate table, the FX matrix and this asset."""
    assert ledger.P2P_ASSET_CURRENCY == BASE_CURRENCY
    assert fx_repo.BASE_CURRENCY == BASE_CURRENCY
    assert fx_matrix.BASE_CURRENCY == BASE_CURRENCY


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SECONDARY_MARKET_PURCHASE", TxType.BUY),
        ("SECONDARY_MARKET_SALE_PRINCIPAL", TxType.PRINCIPAL_REPAYMENT),
        ("TAX_WITHHOLDING", TxType.ADJUSTMENT),
        ("PLATFORM_FEE", TxType.ADJUSTMENT),
        ("BUYBACK_INTEREST", TxType.INTEREST),
        ("LATE_PAYMENT_FEE", TxType.INTEREST),
    ],
)
def test_map_p2p_type_covers_the_lender_b_types(raw: str, expected: TxType) -> None:
    assert ledger.map_p2p_type(raw) is expected
