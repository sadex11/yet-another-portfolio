"""Manual entry: the forms write through the same ledger as every importer."""

import sqlite3

import pytest

from yap.core import read_api
from yap.core.models import AssetClass, NewAsset, PriceSource, TxType

from tests.core.conftest import Seeder


def test_add_asset_creates_it_once(conn: sqlite3.Connection) -> None:
    new = NewAsset(
        asset_class=AssetClass.BOND,
        identifier="S-24 02",
        currency="CZK",
        extra={"interest_rate": 8.5},
    )

    first = read_api.add_asset(conn, new)

    assert read_api.add_asset(conn, new) == first
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1


def test_add_trade_stores_a_signed_transaction_under_manual(
    conn: sqlite3.Connection,
) -> None:
    result = read_api.add_trade(
        conn,
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        date="2026-09-10",
        tx_type=TxType.BUY,
        amount=1040.8,
        currency="EUR",
        quantity=2.0,
        price=520.4,
        price_source=PriceSource.YFINANCE,
    )

    assert result.inserted == 1
    row = conn.execute(
        "SELECT amount, quantity, source, external_id FROM transactions"
    ).fetchone()
    assert row["amount"] == pytest.approx(-1040.8)
    assert row["quantity"] == pytest.approx(2.0)
    assert row["source"] == read_api.MANUAL_SOURCE == "manual"
    assert row["external_id"].startswith("manual:")


def test_a_sell_reuses_the_asset_and_flips_both_signs(
    conn: sqlite3.Connection,
) -> None:
    """The second trade finds the asset the first one created."""
    for tx_type in (TxType.BUY, TxType.SELL):
        read_api.add_trade(
            conn,
            asset_class=AssetClass.ETF,
            identifier="WRLD.DE",
            date="2026-09-10",
            tx_type=tx_type,
            amount=1040.8,
            currency="EUR",
            quantity=2.0,
        )

    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
    sell = conn.execute(
        "SELECT amount, quantity FROM transactions WHERE type = 'SELL'"
    ).fetchone()
    assert sell["amount"] == pytest.approx(1040.8)
    assert sell["quantity"] == pytest.approx(-2.0)


def test_two_identical_manual_entries_are_both_kept(
    conn: sqlite3.Connection,
) -> None:
    """A manual id is a uuid, so a genuine repeat is not mistaken for a dupe."""
    for _ in range(2):
        read_api.add_trade(
            conn,
            asset_class=AssetClass.ETF,
            identifier="WRLD.DE",
            date="2026-09-10",
            tx_type=TxType.BUY,
            amount=100.0,
            currency="EUR",
            quantity=1.0,
        )

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 2


def test_a_fee_is_a_second_trade_against_the_same_asset(
    conn: sqlite3.Connection,
) -> None:
    """There is no ``fee`` argument: a fee is a FEE row, as in every importer."""
    for tx_type, amount in ((TxType.BUY, 1040.8), (TxType.FEE, 2.5)):
        read_api.add_trade(
            conn,
            asset_class=AssetClass.ETF,
            identifier="WRLD.DE",
            date="2026-09-10",
            tx_type=tx_type,
            amount=amount,
            currency="EUR",
        )

    fee = conn.execute(
        "SELECT amount, quantity FROM transactions WHERE type = 'FEE'"
    ).fetchone()
    assert fee["amount"] == pytest.approx(-2.5)
    assert fee["quantity"] is None


def test_add_income_stores_a_positive_amount(conn: sqlite3.Connection) -> None:
    read_api.add_income(
        conn,
        asset_class=AssetClass.BOND,
        identifier="S-24 02",
        date="2026-09-10",
        tx_type=TxType.INTEREST,
        amount=-1250.0,
        currency="CZK",
    )

    row = conn.execute("SELECT type, amount, quantity FROM transactions").fetchone()
    assert row["type"] == "INTEREST"
    assert row["amount"] == pytest.approx(1250.0)
    assert row["quantity"] is None


def test_add_value_snapshot_writes_a_price_row(conn: sqlite3.Connection) -> None:
    written = read_api.add_value_snapshot(
        conn,
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        date="2026-09-10",
        value=51000.0,
        currency="CZK",
    )

    assert written == 1
    row = conn.execute(
        "SELECT p.close, p.source, a.price_source FROM prices p "
        "JOIN assets a ON a.id = p.asset_id"
    ).fetchone()
    assert row["close"] == pytest.approx(51000.0)
    assert row["source"] == "manual"
    assert row["price_source"] == "snapshot"


def test_a_second_snapshot_on_the_same_day_replaces_the_first(
    conn: sqlite3.Connection,
) -> None:
    for value in (51000.0, 52000.0):
        read_api.add_value_snapshot(
            conn,
            asset_class=AssetClass.FUND,
            identifier="Pension Fund",
            date="2026-09-10",
            value=value,
            currency="CZK",
        )

    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1
    assert conn.execute("SELECT close FROM prices").fetchone()[0] == pytest.approx(
        52000.0
    )


def test_a_backfilled_snapshot_leaves_the_days_after_it_alone(
    conn: sqlite3.Connection,
) -> None:
    """Entering a day that was missed must not discard the ones that were not."""
    for day, value in (("2026-09-10", 52000.0), ("2026-09-09", 51000.0)):
        read_api.add_value_snapshot(
            conn,
            asset_class=AssetClass.FUND,
            identifier="Pension Fund",
            date=day,
            value=value,
            currency="CZK",
        )

    assert {
        str(row["date"]): row["close"]
        for row in conn.execute("SELECT date, close FROM prices ORDER BY date")
    } == {"2026-09-09": 51000.0, "2026-09-10": 52000.0}


def test_a_snapshot_is_refused_for_an_asset_priced_per_unit(
    conn: sqlite3.Connection,
) -> None:
    """A total stored as an ETF's close would be multiplied by the units held."""
    read_api.add_trade(
        conn,
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        date="2026-09-10",
        tx_type=TxType.BUY,
        amount=1040.8,
        currency="EUR",
        quantity=2.0,
        price_source=PriceSource.YFINANCE,
    )

    with pytest.raises(ValueError, match="priced per unit"):
        read_api.add_value_snapshot(
            conn,
            asset_class=AssetClass.ETF,
            identifier="WRLD.DE",
            date="2026-09-10",
            value=1040.8,
            currency="EUR",
        )

    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 0


def test_add_asset_never_rewrites_the_asset_it_finds(
    conn: sqlite3.Connection,
) -> None:
    """``get_or_create`` is create-only: a poorer second form wins nothing."""
    first = read_api.add_asset(
        conn,
        NewAsset(
            asset_class=AssetClass.BOND,
            identifier="S-24 02",
            currency="CZK",
            name="Bond S-24 02",
            isin="XX0000000074",
            extra={"interest_rate": 8.5},
        ),
    )

    again = read_api.add_asset(
        conn,
        NewAsset(
            asset_class=AssetClass.BOND,
            identifier="S-24 02",
            currency="EUR",
            name=None,
            price_source=PriceSource.YFINANCE,
        ),
    )

    assert again == first
    row = conn.execute(
        "SELECT currency, name, isin, price_source FROM assets"
    ).fetchone()
    assert row["currency"] == "CZK"
    assert row["name"] == "Bond S-24 02"
    assert row["isin"] == "XX0000000074"
    assert row["price_source"] == "none"


def test_add_p2p_transaction_maps_the_platform_type(
    conn: sqlite3.Connection,
) -> None:
    result = read_api.add_p2p_transaction(
        conn,
        platform="Lender A",
        date="2026-09-10",
        raw_type="REPAYMENT_INTEREST",
        amount=0.32,
        loan_id="5001",
        country="Lithuania",
        loan_status="CURRENT",
    )

    assert result.inserted == 1
    row = conn.execute(
        "SELECT t.type, t.amount, t.source, t.external_id, a.asset_class "
        "FROM transactions t JOIN assets a ON a.id = t.asset_id"
    ).fetchone()
    assert row["type"] == "INTEREST"
    assert row["amount"] == pytest.approx(0.32)
    assert row["asset_class"] == "p2p"
    assert row["source"] == "manual"
    assert row["external_id"].startswith("manual:")


def test_manual_p2p_rows_reach_the_p2p_metrics(conn: sqlite3.Connection) -> None:
    from yap.core.metrics import p2p

    read_api.add_p2p_transaction(
        conn,
        platform="Lender A",
        date="2026-09-10",
        raw_type="INVESTMENT",
        amount=-22.0,
        loan_id="5001",
        country="Lithuania",
        loan_status="CURRENT",
    )

    stored = read_api.transactions(conn, asset_class=AssetClass.P2P)

    assert p2p.outstanding_principal(stored) == pytest.approx(22.0)
    assert stored.loc[0, "loan_id"] == "5001"


def test_a_manual_trade_shows_up_in_the_reads(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A form write and a synced one are the same row to every reader."""
    before = read_api.sync_version(conn)

    read_api.add_trade(
        conn,
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        date="2026-09-10",
        tx_type=TxType.BUY,
        amount=1040.8,
        currency="EUR",
        quantity=2.0,
        price=520.4,
        price_source=PriceSource.YFINANCE,
    )

    assert read_api.sync_version(conn) != before
    stored = read_api.transactions(conn)
    assert list(stored["identifier"]) == ["WRLD.DE"]

    asset_id = int(conn.execute("SELECT id FROM assets").fetchone()["id"])
    seed.price(asset_id=asset_id, date="2026-09-10", close=520.4)
    held = read_api.positions(conn, as_of="2026-09-10", display_ccy="EUR")
    assert held.loc[0, "quantity"] == pytest.approx(2.0)
    assert held.loc[0, "value"] == pytest.approx(2 * 520.4)


def test_a_corrected_snapshot_changes_the_sync_version(
    conn: sqlite3.Connection,
) -> None:
    """Replacing a day writes no extra row, so the count alone cannot say so."""
    read_api.add_value_snapshot(
        conn,
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        date="2026-09-10",
        value=51000.0,
        currency="CZK",
    )
    # ``fetched_at`` has one-second resolution: a form cannot be submitted
    # twice inside one second, but a test can.
    conn.execute("UPDATE prices SET fetched_at = '2000-01-01 00:00:00'")
    before = read_api.sync_version(conn)

    read_api.add_value_snapshot(
        conn,
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        date="2026-09-10",
        value=52000.0,
        currency="CZK",
    )

    assert read_api.sync_version(conn) != before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tx_type": "NOT_A_TYPE"},
        {"asset_class": "not_a_class"},
    ],
)
def test_a_value_no_enum_accepts_is_refused(
    conn: sqlite3.Connection, kwargs: dict[str, str]
) -> None:
    """The form hands over whatever was typed; core refuses it before the write."""
    call = {
        "asset_class": AssetClass.ETF,
        "identifier": "WRLD.DE",
        "date": "2026-09-10",
        "tx_type": TxType.BUY,
        "amount": 100.0,
        "currency": "EUR",
        **kwargs,
    }

    with pytest.raises(ValueError):
        read_api.add_trade(conn, **call)  # type: ignore[arg-type]

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
