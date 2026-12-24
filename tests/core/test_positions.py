"""One row per holding, valued at a chosen day in a chosen currency."""

import pandas as pd
import pytest

from yap.core.metrics.positions import POSITION_COLUMNS, build_positions
from yap.core.models import AssetClass, Ledger

ASSETS = pd.DataFrame(
    {
        "id": [1, 2, 3],
        "asset_class": ["etf", "fund", "bond"],
        "identifier": ["WRLD.DE", "Pension Fund", "S-24 02"],
        "isin": ["XX0000000017", None, None],
        "name": ["iShares Core S&P 500", "Pension Fund", "S-24 02"],
        "currency": ["EUR", "CZK", "CZK"],
        "price_source": ["yfinance", "snapshot", "none"],
        "source_ref": [None, None, None],
        "extra": ["{}", "{}", "{}"],
        "created_at": ["2026-01-01"] * 3,
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "asset_id": [1, 2, 3, 3],
        "asset_class": ["etf", "fund", "bond", "bond"],
        "identifier": ["WRLD.DE", "Pension Fund", "S-24 02", "S-24 02"],
        "name": ["iShares", "Pension Fund", "S-24 02", "S-24 02"],
        "date": ["2026-09-07", "2026-09-07", "2026-09-07", "2026-09-10"],
        "type": ["BUY", "BUY", "BUY", "INTEREST"],
        "quantity": [2.0, None, 1.0, None],
        "price": [500.0, None, 25000.0, None],
        "amount": [-1000.0, -50000.0, -25000.0, 1250.0],
        "currency": ["EUR", "CZK", "CZK", "CZK"],
        "source": ["ibkr", "manual", "manual", "bond_shop"],
        "external_id": ["a", "b", "c", "d"],
        "extra": ["{}"] * 4,
        "imported_at": ["2026-09-10"] * 4,
    }
)

PRICES = pd.DataFrame(
    {
        "asset_id": [1, 1, 2],
        "date": ["2026-09-07", "2026-09-10", "2026-09-10"],
        "close": [500.0, 520.0, 51000.0],
        "currency": ["EUR", "EUR", "CZK"],
        "source": ["yfinance", "yfinance", "legacy_fund_values"],
    }
)

FX = pd.DataFrame(
    {
        "date": ["2026-09-07", "2026-09-10"],
        "base": ["EUR", "EUR"],
        "quote": ["CZK", "CZK"],
        "rate": [25.0, 25.0],
        "source": ["ecb", "ecb"],
    }
)

LEDGER = Ledger(assets=ASSETS, transactions=TRANSACTIONS, prices=PRICES, fx=FX)


def test_positions_have_the_documented_columns() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK")

    assert list(frame.columns) == list(POSITION_COLUMNS)
    assert len(frame) == 3


def test_a_priced_asset_is_quantity_times_close_in_the_display_currency() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    etf = frame.loc["WRLD.DE"]
    assert etf["quantity"] == pytest.approx(2.0)
    assert etf["price_native"] == pytest.approx(520.0)
    assert etf["price_currency"] == "EUR"
    assert etf["price_date"] == "2026-09-10"
    assert etf["value"] == pytest.approx(2 * 520.0 * 25.0)
    assert etf["net_invested"] == pytest.approx(1000.0 * 25.0)
    assert etf["pnl"] == pytest.approx(etf["value"] - etf["net_invested"])


def test_a_snapshot_asset_uses_its_stored_total() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    fund = frame.loc["Pension Fund"]
    assert fund["value"] == pytest.approx(51000.0)
    assert fund["net_invested"] == pytest.approx(50000.0)
    assert fund["pnl"] == pytest.approx(1000.0)
    assert fund["pnl_pct"] == pytest.approx(1000.0 / 50000.0)


def test_an_unpriced_asset_falls_back_to_cost_and_counts_its_income() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    bond = frame.loc["S-24 02"]
    assert bond["value"] == pytest.approx(25000.0)
    assert bond["income"] == pytest.approx(1250.0)
    assert bond["pnl"] == pytest.approx(1250.0)


def test_an_asset_without_a_close_has_none_not_nan_in_its_price_columns() -> None:
    """ "No close" is the absence of a price, not the number NaN."""
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    bond = frame.loc["S-24 02"]
    assert bond["price_native"] is None
    assert bond["price_currency"] is None
    assert bond["price_date"] is None
    for column in ("price_native", "price_currency", "price_date"):
        assert frame[column].dtype == object


def test_weights_sum_to_one() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK")

    assert frame["weight"].sum() == pytest.approx(1.0)


def test_valuing_at_an_earlier_day_uses_that_days_data() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-07", display_ccy="CZK").set_index(
        "identifier"
    )

    assert frame.loc["WRLD.DE", "value"] == pytest.approx(2 * 500.0 * 25.0)
    # The snapshot has no close yet on the 7th, so it shows what was put in.
    assert frame.loc["Pension Fund", "value"] == pytest.approx(50000.0)
    assert frame.loc["S-24 02", "income"] == pytest.approx(0.0)


def test_display_currency_changes_every_money_column() -> None:
    czk = build_positions(LEDGER, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )
    eur = build_positions(LEDGER, as_of="2026-09-10", display_ccy="EUR").set_index(
        "identifier"
    )

    assert eur.loc["WRLD.DE", "value"] == pytest.approx(
        czk["value"].loc["WRLD.DE"] / 25.0
    )
    assert eur.loc["WRLD.DE", "price_native"] == pytest.approx(520.0)


def test_filtering_by_class_keeps_only_that_class() -> None:
    frame = build_positions(
        LEDGER, as_of="2026-09-10", display_ccy="CZK", asset_class=AssetClass.ETF
    )

    assert list(frame["identifier"]) == ["WRLD.DE"]
    assert frame["weight"].iloc[0] == pytest.approx(1.0)


def test_an_empty_ledger_returns_an_empty_but_typed_frame() -> None:
    empty = Ledger(
        assets=pd.DataFrame(columns=ASSETS.columns),
        transactions=pd.DataFrame(columns=TRANSACTIONS.columns),
        prices=pd.DataFrame(columns=PRICES.columns),
        fx=pd.DataFrame(columns=FX.columns),
    )

    frame = build_positions(empty, as_of="2026-09-10", display_ccy="CZK")

    assert frame.empty
    assert list(frame.columns) == list(POSITION_COLUMNS)


def test_an_asset_with_no_transactions_yet_is_worth_nothing_not_nan() -> None:
    ledger = Ledger(
        assets=ASSETS,
        transactions=TRANSACTIONS[TRANSACTIONS["asset_id"] != 3],
        prices=PRICES,
        fx=FX,
    )

    frame = build_positions(ledger, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    assert frame.loc["S-24 02", "value"] == pytest.approx(0.0)
    assert frame.loc["S-24 02", "net_invested"] == pytest.approx(0.0)
    assert pd.isna(frame.loc["S-24 02", "pnl_pct"])


def test_a_day_before_the_first_transaction_holds_nothing() -> None:
    frame = build_positions(LEDGER, as_of="2026-09-01", display_ccy="CZK")

    assert len(frame) == 3
    assert frame["value"].tolist() == [0.0, 0.0, 0.0]
    assert frame["weight"].tolist() == [0.0, 0.0, 0.0]
    assert frame["price_native"].tolist() == [None, None, None]


def test_a_sold_out_holding_is_worth_nothing_and_keeps_its_realised_pnl() -> None:
    sale = pd.DataFrame(
        {
            "id": [5],
            "asset_id": [1],
            "asset_class": ["etf"],
            "identifier": ["WRLD.DE"],
            "name": ["iShares"],
            "date": ["2026-09-10"],
            "type": ["SELL"],
            "quantity": [-2.0],
            "price": [520.0],
            "amount": [1040.0],
            "currency": ["EUR"],
            "source": ["ibkr"],
            "external_id": ["e"],
            "extra": ["{}"],
            "imported_at": ["2026-09-10"],
        }
    )
    ledger = Ledger(
        assets=ASSETS,
        transactions=pd.concat([TRANSACTIONS, sale], ignore_index=True),
        prices=PRICES,
        fx=FX,
    )

    frame = build_positions(ledger, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    etf = frame.loc["WRLD.DE"]
    assert etf["quantity"] == pytest.approx(0.0)
    assert etf["value"] == pytest.approx(0.0)
    # The sale returned more than the buy cost, so the cost basis went negative
    # and the whole gain sits in ``pnl``; a percentage of it would be nonsense.
    assert etf["net_invested"] == pytest.approx(-40.0 * 25.0)
    assert etf["pnl"] == pytest.approx(40.0 * 25.0)
    assert pd.isna(etf["pnl_pct"])
