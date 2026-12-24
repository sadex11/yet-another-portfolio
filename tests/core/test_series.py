"""Cumulative cost basis, forward-filled prices and portfolio value."""

import pandas as pd
import pytest

from yap.core.metrics.fx_matrix import (
    MissingFx,
    convert_at_date,
    daily_grid,
    to_display_matrix,
)
from yap.core.metrics.series import (
    CostBasis,
    cost_basis_series,
    price_matrix,
    snapshot_keys,
    value_matrix,
    value_series_frame,
)

GRID = daily_grid("2026-09-07", "2026-09-10")

RATES = pd.DataFrame(
    {
        "date": ["2026-09-07", "2026-09-10"],
        "base": ["EUR", "EUR"],
        "quote": ["CZK", "CZK"],
        "rate": [25.0, 25.0],
        "source": ["ecb", "ecb"],
    }
)

TX = pd.DataFrame(
    {
        "asset_id": [1, 1, 2, 1],
        "date": ["2026-09-07", "2026-09-09", "2026-09-07", "2026-09-10"],
        "type": ["BUY", "DIVIDEND", "BUY", "SELL"],
        "quantity": [2.0, None, 10.0, -1.0],
        "amount_display": [-200.0, 5.0, -1000.0, 120.0],
    }
)


def test_cost_basis_accumulates_quantity_invested_and_income() -> None:
    cost = cost_basis_series(TX, GRID)

    assert isinstance(cost, CostBasis)
    assert cost.quantity.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(2.0)
    assert cost.quantity.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(1.0)
    assert cost.invested.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(200.0)
    # A sale reduces the cost basis by the cash it returned.
    assert cost.invested.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(80.0)
    assert cost.income.loc[pd.Timestamp("2026-09-08"), 1] == pytest.approx(0.0)
    assert cost.income.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(5.0)
    assert cost.invested.loc[pd.Timestamp("2026-09-10"), 2] == pytest.approx(1000.0)


def test_days_without_transactions_keep_the_previous_totals() -> None:
    cost = cost_basis_series(TX, GRID)

    assert cost.invested[1].tolist() == [
        pytest.approx(200.0),
        pytest.approx(200.0),
        pytest.approx(200.0),
        pytest.approx(80.0),
    ]


def test_an_empty_ledger_yields_empty_frames_on_the_grid() -> None:
    cost = cost_basis_series(pd.DataFrame(columns=TX.columns), GRID)

    assert list(cost.quantity.index) == list(GRID)
    assert cost.quantity.empty or cost.quantity.shape[1] == 0


def test_unknown_types_never_reach_the_totals() -> None:
    tx = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "date": ["2026-09-07", "2026-09-08"],
            "type": ["BUY", "UNKNOWN"],
            "quantity": [1.0, None],
            "amount_display": [-100.0, -50.0],
        }
    )

    cost = cost_basis_series(tx, GRID)

    assert cost.invested.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(100.0)
    assert cost.income.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(0.0)


def test_a_transaction_from_before_the_window_opens_the_balance() -> None:
    tx = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "date": ["2026-01-02", "2026-09-09"],
            "type": ["BUY", "BUY"],
            "quantity": [5.0, 1.0],
            "amount_display": [-500.0, -100.0],
        }
    )

    cost = cost_basis_series(tx, GRID)

    # The January buy is carried in on the first day of the window ...
    assert cost.quantity.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(5.0)
    assert cost.invested.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(500.0)
    # ... and the one inside the window still lands on its own day.
    assert cost.quantity.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(6.0)


def test_a_transaction_after_the_window_has_not_happened_yet() -> None:
    tx = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "date": ["2026-09-08", "2026-12-24"],
            "type": ["BUY", "BUY"],
            "quantity": [1.0, 99.0],
            "amount_display": [-100.0, -9900.0],
        }
    )

    cost = cost_basis_series(tx, GRID)

    assert cost.quantity.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(1.0)
    assert cost.invested.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(100.0)


def test_a_ledger_entirely_after_the_window_yields_empty_frames() -> None:
    tx = pd.DataFrame(
        {
            "asset_id": [1],
            "date": ["2026-12-24"],
            "type": ["BUY"],
            "quantity": [1.0],
            "amount_display": [-100.0],
        }
    )

    cost = cost_basis_series(tx, GRID)

    assert list(cost.quantity.index) == list(GRID)
    assert cost.quantity.shape[1] == 0


def test_price_matrix_forward_fills_and_converts() -> None:
    prices = pd.DataFrame(
        {
            "asset_id": [1, 1, 2],
            "date": ["2026-09-07", "2026-09-10", "2026-09-07"],
            "close": [100.0, 110.0, 50.0],
            "currency": ["EUR", "EUR", "CZK"],
            "source": ["yfinance"] * 3,
        }
    )
    fx = to_display_matrix(RATES, GRID, "CZK")

    matrix = price_matrix(prices, fx, GRID)

    assert matrix.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(2500.0)
    assert matrix.loc[pd.Timestamp("2026-09-08"), 1] == pytest.approx(2500.0)
    assert matrix.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(2750.0)
    assert matrix.loc[pd.Timestamp("2026-09-10"), 2] == pytest.approx(50.0)


def test_price_matrix_reports_a_currency_it_cannot_convert() -> None:
    prices = pd.DataFrame(
        {
            "asset_id": [1],
            "date": ["2026-09-07"],
            "close": [100.0],
            "currency": ["PLN"],
            "source": ["yfinance"],
        }
    )
    fx = to_display_matrix(RATES, GRID, "CZK")

    with pytest.raises(MissingFx):
        price_matrix(prices, fx, GRID)


def test_price_matrix_refuses_a_close_it_has_no_rate_for_yet() -> None:
    prices = pd.DataFrame(
        {
            "asset_id": [1],
            "date": ["2026-09-07"],
            "close": [100.0],
            "currency": ["EUR"],
            "source": ["yfinance"],
        }
    )
    # The display currency itself only gets a rate on the 9th, so the 7th has
    # a close but nothing to convert it with.
    late = RATES.assign(date=["2026-09-09", "2026-09-10"])
    fx = to_display_matrix(late, GRID, "CZK")

    with pytest.raises(MissingFx) as raised:
        price_matrix(prices, fx, GRID)

    assert raised.value.missing == [("EUR", "2026-09-07")]


def test_price_matrix_converts_once_the_rate_starts_in_time() -> None:
    prices = pd.DataFrame(
        {
            "asset_id": [1],
            "date": ["2026-09-07"],
            "close": [100.0],
            "currency": ["EUR"],
            "source": ["yfinance"],
        }
    )
    fx = to_display_matrix(RATES, GRID, "CZK")

    assert price_matrix(prices, fx, GRID).loc[
        pd.Timestamp("2026-09-07"), 1
    ] == pytest.approx(2500.0)


def test_price_matrix_with_no_prices_is_empty_but_on_the_grid() -> None:
    fx = to_display_matrix(RATES, GRID, "CZK")

    matrix = price_matrix(
        pd.DataFrame(columns=["asset_id", "date", "close", "currency", "source"]),
        fx,
        GRID,
    )

    assert list(matrix.index) == list(GRID)
    assert matrix.shape[1] == 0


def test_value_matrix_multiplies_priced_assets_and_copies_snapshots() -> None:
    cost = cost_basis_series(TX, GRID)
    price = pd.DataFrame(
        {1: [100.0, 100.0, 100.0, 110.0], 2: [900.0, 900.0, 900.0, 950.0]},
        index=GRID,
    )

    value = value_matrix(cost, price, snapshot_assets={2})

    assert value.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(200.0)
    assert value.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(110.0)
    assert value.loc[pd.Timestamp("2026-09-10"), 2] == pytest.approx(950.0)


def test_an_asset_without_a_price_falls_back_to_what_it_cost() -> None:
    cost = cost_basis_series(TX, GRID)
    price = pd.DataFrame({1: [None, None, 100.0, 110.0]}, index=GRID, dtype="float64")

    value = value_matrix(cost, price, snapshot_assets=set())

    assert value.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(200.0)
    assert value.loc[pd.Timestamp("2026-09-09"), 1] == pytest.approx(200.0)
    assert value.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(110.0)
    # An asset with no price column at all still shows its cost basis.
    assert value.loc[pd.Timestamp("2026-09-10"), 2] == pytest.approx(1000.0)


def test_an_over_repaid_unpriced_asset_is_worth_nothing_not_minus_the_profit() -> None:
    """A bond bought for 25 000 and repaid 30 000 is worth 0, at +5 000 profit."""
    tx = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "date": ["2026-09-07", "2026-09-09"],
            "type": ["BUY", "SELL"],
            "quantity": [1.0, -1.0],
            "amount_display": [-25000.0, 30000.0],
        }
    )
    cost = cost_basis_series(tx, GRID)

    value = value_matrix(
        cost, pd.DataFrame(index=GRID, dtype="float64"), snapshot_assets=set()
    )

    assert cost.invested.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(-5000.0)
    assert value.loc[pd.Timestamp("2026-09-07"), 1] == pytest.approx(25000.0)
    assert value.loc[pd.Timestamp("2026-09-10"), 1] == pytest.approx(0.0)

    frame = value_series_frame(value, cost)
    last = frame.iloc[-1]
    assert last["value"] == pytest.approx(0.0)
    assert last["pnl"] == pytest.approx(5000.0)


def test_a_p2p_position_repaid_beyond_the_window_keeps_the_weights_sane() -> None:
    """A negative outstanding must not give the line a negative weight."""
    tx = pd.DataFrame(
        {
            "asset_id": [1, 2],
            "date": ["2026-09-07", "2026-09-07"],
            "type": ["PRINCIPAL_REPAYMENT", "BUY"],
            "quantity": [None, 1.0],
            "amount_display": [400.0, -600.0],
        }
    )
    cost = cost_basis_series(tx, GRID)

    value = value_matrix(
        cost, pd.DataFrame(index=GRID, dtype="float64"), snapshot_assets=set()
    )

    last = value.loc[pd.Timestamp("2026-09-10")].to_numpy(dtype="float64")
    assert list(value.columns) == [1, 2]
    assert list(last) == [pytest.approx(0.0), pytest.approx(600.0)]
    total = float(last.sum())
    assert total == pytest.approx(600.0)
    assert list(last / total) == [pytest.approx(0.0), pytest.approx(1.0)]


def test_a_fee_raises_the_cost_basis_and_lowers_the_pnl() -> None:
    tx = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "date": ["2026-09-07", "2026-09-07"],
            "type": ["BUY", "FEE"],
            "quantity": [1.0, None],
            "amount_display": [-1000.0, -5.0],
        }
    )
    cost = cost_basis_series(tx, GRID)
    price = pd.DataFrame({1: [1000.0] * 4}, index=GRID, dtype="float64")

    frame = value_series_frame(value_matrix(cost, price, snapshot_assets=set()), cost)

    last = frame.iloc[-1]
    assert last["net_invested"] == pytest.approx(1005.0)
    assert last["income_cum"] == pytest.approx(0.0)
    assert last["pnl"] == pytest.approx(-5.0)


def test_a_priced_asset_nobody_bought_is_not_a_holding() -> None:
    cost = cost_basis_series(TX, GRID)
    price = pd.DataFrame(
        {1: [100.0] * 4, 2: [110.0] * 4, 9: [4242.0] * 4}, index=GRID, dtype="float64"
    )

    value = value_matrix(cost, price, snapshot_assets=set())

    assert 9 not in value.columns
    # ... and it cannot leak into a keyed breakdown as an "unknown" series.
    frame = value_series_frame(value, cost, keys={1: "etf", 2: "fund"})
    assert set(frame["key"]) == {"etf", "fund"}


def test_value_series_frame_totals_the_portfolio_and_computes_pnl() -> None:
    cost = cost_basis_series(TX, GRID)
    price = pd.DataFrame(
        {1: [100.0, 100.0, 100.0, 110.0], 2: [110.0, 110.0, 110.0, 120.0]},
        index=GRID,
    )
    value = value_matrix(cost, price, snapshot_assets=set())

    frame = value_series_frame(value, cost)

    assert list(frame.columns) == [
        "date",
        "key",
        "value",
        "net_invested",
        "income_cum",
        "pnl",
    ]
    assert set(frame["key"]) == {"total"}
    last = frame.iloc[-1]
    assert last["value"] == pytest.approx(1 * 110.0 + 10 * 120.0)
    assert last["net_invested"] == pytest.approx(80.0 + 1000.0)
    assert last["income_cum"] == pytest.approx(5.0)
    assert last["pnl"] == pytest.approx(
        last["value"] - last["net_invested"] + last["income_cum"]
    )


def test_value_series_frame_groups_by_the_given_keys() -> None:
    cost = cost_basis_series(TX, GRID)
    price = pd.DataFrame({1: [100.0] * 4, 2: [110.0] * 4}, index=GRID, dtype="float64")
    value = value_matrix(cost, price, snapshot_assets=set())

    frame = value_series_frame(value, cost, keys={1: "etf", 2: "fund"})

    assert set(frame["key"]) == {"etf", "fund"}
    assert len(frame) == 2 * len(GRID)
    etf_last = frame[(frame["key"] == "etf")].iloc[-1]
    assert etf_last["value"] == pytest.approx(100.0)


def test_value_series_frame_of_an_empty_portfolio_is_a_flat_total() -> None:
    cost = cost_basis_series(pd.DataFrame(columns=TX.columns), GRID)

    frame = value_series_frame(pd.DataFrame(index=GRID, dtype="float64"), cost)

    assert len(frame) == len(GRID)
    assert set(frame["key"]) == {"total"}
    assert frame["value"].tolist() == [0.0] * len(GRID)
    assert frame["pnl"].tolist() == [0.0] * len(GRID)


# --- Golden portfolio -------------------------------------------------------
#
# Four assets over a week that contains a weekend, priced in two currencies
# with an FX rate that moves on the Monday, plus a bond that has no price at
# all and a fund whose "close" is a total. Every number below is hand-computed
# in the comments, so a regression has to explain itself.

GOLD_GRID = daily_grid("2026-09-04", "2026-09-08")  # Fri .. Tue

GOLD_RATES = pd.DataFrame(
    {
        "date": ["2026-09-04", "2026-09-07"],
        "base": ["EUR", "EUR"],
        "quote": ["CZK", "CZK"],
        "rate": [25.0, 24.0],
        "source": ["ecb", "ecb"],
    }
)

# asset 1 etf (EUR), 2 stock (CZK, priced only from Monday), 3 bond (no price),
# 4 fund (snapshot totals).
GOLD_TX = pd.DataFrame(
    {
        "asset_id": [1, 2, 3, 4, 3, 1, 2, 1],
        "date": [
            "2026-09-04",
            "2026-09-04",
            "2026-09-04",
            "2026-09-04",
            "2026-09-07",
            "2026-09-07",
            "2026-09-08",
            "2026-09-08",
        ],
        "type": [
            "BUY",
            "BUY",
            "BUY",
            "BUY",
            "INTEREST",
            "SELL",
            "DIVIDEND",
            "UNKNOWN",
        ],
        "quantity": [2.0, 10.0, 1.0, None, None, -1.0, None, None],
        "amount": [-100.0, -1000.0, -5000.0, -3000.0, 50.0, 60.0, 30.0, -999.0],
        "currency": ["EUR", "CZK", "CZK", "CZK", "CZK", "EUR", "CZK", "EUR"],
    }
)

GOLD_PRICES = pd.DataFrame(
    {
        "asset_id": [1, 1, 2, 2, 4, 4],
        "date": [
            "2026-09-04",
            "2026-09-07",
            "2026-09-07",
            "2026-09-08",
            "2026-09-04",
            "2026-09-08",
        ],
        "close": [50.0, 55.0, 105.0, 108.0, 3000.0, 3100.0],
        "currency": ["EUR", "EUR", "CZK", "CZK", "CZK", "CZK"],
        "source": ["yfinance"] * 4 + ["snapshot"] * 2,
    }
)

FRIDAY = pd.Timestamp("2026-09-04")
SUNDAY = pd.Timestamp("2026-09-06")
TUESDAY = pd.Timestamp("2026-09-08")


def _golden() -> tuple[CostBasis, pd.DataFrame]:
    fx = to_display_matrix(GOLD_RATES, GOLD_GRID, "CZK")
    tx = convert_at_date(GOLD_TX, fx)
    cost = cost_basis_series(tx, GOLD_GRID)
    price = price_matrix(GOLD_PRICES, fx, GOLD_GRID)
    return cost, value_matrix(cost, price, snapshot_assets={4})


def test_golden_prices_forward_fill_over_the_weekend_and_convert_per_day() -> None:
    fx = to_display_matrix(GOLD_RATES, GOLD_GRID, "CZK")

    price = price_matrix(GOLD_PRICES, fx, GOLD_GRID)

    # EUR 50 x 25 CZK on Friday, still Friday's close over the weekend ...
    assert price.loc[FRIDAY, 1] == pytest.approx(1250.0)
    assert price.loc[SUNDAY, 1] == pytest.approx(1250.0)
    # ... and Monday's close at Monday's weaker rate: 55 x 24.
    assert price.loc[TUESDAY, 1] == pytest.approx(1320.0)
    # A CZK asset is never moved by FX, and has no close before Monday.
    assert pd.isna(price.loc[FRIDAY, 2])
    assert price.loc[TUESDAY, 2] == pytest.approx(108.0)
    # The bond has no price row at all.
    assert 3 not in price.columns


def test_golden_values_at_three_dates() -> None:
    _, value = _golden()

    # Friday: the etf is 2 x 1250; the stock has no close yet, so it shows the
    # 1000 CZK it cost; the bond falls back the same way; the fund's snapshot
    # is already a total.
    assert value.loc[FRIDAY, 1] == pytest.approx(2500.0)
    assert value.loc[FRIDAY, 2] == pytest.approx(1000.0)
    assert value.loc[FRIDAY, 3] == pytest.approx(5000.0)
    assert value.loc[FRIDAY, 4] == pytest.approx(3000.0)

    # Sunday: nothing traded and nothing priced, so Friday stands.
    sunday = {asset: value.loc[SUNDAY, asset] for asset in (1, 2, 3, 4)}
    assert sunday == pytest.approx({1: 2500.0, 2: 1000.0, 3: 5000.0, 4: 3000.0})

    # Tuesday: one etf unit left at Monday's converted close, the stock at its
    # own close, the bond still at cost, the fund at its new snapshot.
    assert value.loc[TUESDAY, 1] == pytest.approx(1320.0)
    assert value.loc[TUESDAY, 2] == pytest.approx(1080.0)
    assert value.loc[TUESDAY, 3] == pytest.approx(5000.0)
    assert value.loc[TUESDAY, 4] == pytest.approx(3100.0)


def test_golden_cost_basis_drops_on_the_sale_and_ignores_unknown() -> None:
    cost, _ = _golden()

    # 100 EUR x 25 in, then 60 EUR x 24 back out: 2500 - 1440.
    assert cost.invested.loc[FRIDAY, 1] == pytest.approx(2500.0)
    assert cost.invested.loc[TUESDAY, 1] == pytest.approx(1060.0)
    assert cost.quantity.loc[TUESDAY, 1] == pytest.approx(1.0)
    # The UNKNOWN row on Tuesday moved neither the cost basis nor the income.
    assert cost.income.loc[TUESDAY, 1] == pytest.approx(0.0)
    assert cost.income.loc[TUESDAY, 2] == pytest.approx(30.0)
    assert cost.income.loc[TUESDAY, 3] == pytest.approx(50.0)


def test_golden_totals_and_pnl_at_three_dates() -> None:
    cost, value = _golden()

    frame = value_series_frame(value, cost).set_index("date")

    # Nothing has moved on day one: value is what went in.
    assert frame.loc[FRIDAY, "value"] == pytest.approx(11500.0)
    assert frame.loc[FRIDAY, "net_invested"] == pytest.approx(11500.0)
    assert frame.loc[FRIDAY, "pnl"] == pytest.approx(0.0)

    assert frame.loc[SUNDAY, "value"] == pytest.approx(11500.0)
    assert frame.loc[SUNDAY, "pnl"] == pytest.approx(0.0)

    # 1320 + 1080 + 5000 + 3100 against 1060 + 1000 + 5000 + 3000, plus 80 income.
    assert frame.loc[TUESDAY, "value"] == pytest.approx(10500.0)
    assert frame.loc[TUESDAY, "net_invested"] == pytest.approx(10060.0)
    assert frame.loc[TUESDAY, "income_cum"] == pytest.approx(80.0)
    assert frame.loc[TUESDAY, "pnl"] == pytest.approx(520.0)


def test_golden_splits_by_asset_class_keys() -> None:
    cost, value = _golden()

    frame = value_series_frame(
        value, cost, keys={1: "etf", 2: "stock", 3: "bond", 4: "fund"}
    )
    tuesday = frame[frame["date"] == TUESDAY].set_index("key")

    assert set(tuesday.index) == {"etf", "stock", "bond", "fund"}
    assert tuesday.loc["bond", "value"] == pytest.approx(5000.0)
    assert tuesday.loc["bond", "net_invested"] == pytest.approx(5000.0)
    assert tuesday.loc["bond", "income_cum"] == pytest.approx(50.0)
    assert tuesday.loc["bond", "pnl"] == pytest.approx(50.0)
    assert tuesday.loc["etf", "pnl"] == pytest.approx(1320.0 - 1060.0)
    # The keyed split is the total, sliced.
    assert tuesday["pnl"].sum() == pytest.approx(520.0)


def test_snapshot_keys_flags_only_keys_with_a_snapshot_asset() -> None:
    columns = pd.Index([1, 2, 3])
    keys = {1: "fund", 2: "fund", 3: "bond"}

    result = snapshot_keys(columns, keys, snapshot_asset_ids={2})

    assert result == {"fund"}


def test_snapshot_keys_with_no_key_mapping_returns_total_when_any_tainted() -> None:
    columns = pd.Index([1, 2])

    result = snapshot_keys(columns, None, snapshot_asset_ids={2})

    assert result == {"total"}


def test_snapshot_keys_empty_when_nothing_tainted() -> None:
    columns = pd.Index([1, 2])

    result = snapshot_keys(columns, None, snapshot_asset_ids=set())

    assert result == set()
