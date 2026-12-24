"""Income per period, split however the page wants it."""

import pandas as pd
import pytest

from yap.core.metrics.fx_matrix import (
    MissingFx,
    convert_at_date,
    daily_grid,
    to_display_matrix,
)
from yap.core.metrics.income import income_frame, income_total

TX = pd.DataFrame(
    {
        "asset_id": [1, 1, 2, 2, 1],
        "asset_class": ["stock", "stock", "bond", "bond", "stock"],
        "identifier": ["KOMB.PR", "KOMB.PR", "S-24 02", "S-24 02", "KOMB.PR"],
        "date": [
            "2026-01-15",
            "2026-02-20",
            "2026-02-28",
            "2026-03-31",
            "2026-03-02",
        ],
        "type": ["DIVIDEND", "BUY", "INTEREST", "INTEREST", "ADJUSTMENT"],
        "amount_display": [100.0, -5000.0, 250.0, 250.0, -3.0],
    }
)


def test_only_income_types_count() -> None:
    assert income_total(TX) == pytest.approx(100.0 + 250.0 + 250.0 - 3.0)


def test_monthly_income_has_one_row_per_month_with_income() -> None:
    frame = income_frame(TX, freq="M")

    assert list(frame.columns) == ["date", "key", "income"]
    assert list(frame["date"].dt.strftime("%Y-%m-%d")) == [
        "2026-01-01",
        "2026-02-01",
        "2026-03-01",
    ]
    assert list(frame["income"]) == [
        pytest.approx(100.0),
        pytest.approx(250.0),
        pytest.approx(247.0),
    ]
    assert set(frame["key"]) == {"total"}


def test_yearly_and_quarterly_periods() -> None:
    yearly = income_frame(TX, freq="Y")
    quarterly = income_frame(TX, freq="Q")

    assert len(yearly) == 1
    assert yearly["income"].iloc[0] == pytest.approx(597.0)
    assert list(quarterly["date"].dt.strftime("%Y-%m-%d")) == ["2026-01-01"]


def test_daily_income_keeps_each_payment_day() -> None:
    frame = income_frame(TX, freq="D")

    assert list(frame["date"].dt.strftime("%Y-%m-%d")) == [
        "2026-01-15",
        "2026-02-28",
        "2026-03-02",
        "2026-03-31",
    ]


def test_splitting_by_a_column_gives_one_series_each() -> None:
    frame = income_frame(TX, freq="M", by="asset_class")

    assert set(frame["key"]) == {"stock", "bond"}
    stock = frame[frame["key"] == "stock"]
    assert stock["income"].sum() == pytest.approx(97.0)


def test_splitting_by_asset_keeps_every_holding_apart() -> None:
    frame = income_frame(TX, freq="Y", by="identifier")

    assert dict(zip(frame["key"], frame["income"])) == {
        "KOMB.PR": pytest.approx(97.0),
        "S-24 02": pytest.approx(500.0),
    }


def test_a_month_without_income_gets_no_row() -> None:
    # January and March pay, February does not: the gap is absent rather than
    # zero, so a caller that wants a dense axis reindexes onto its own grid.
    sparse = TX[TX["date"] != "2026-02-28"]

    frame = income_frame(sparse, freq="M")

    assert list(frame["date"].dt.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-03-01"]


def test_fees_and_unknown_rows_are_not_income() -> None:
    noise = pd.DataFrame(
        {
            "asset_id": [1, 1, 1],
            "asset_class": ["stock", "stock", "stock"],
            "identifier": ["KOMB.PR", "KOMB.PR", "KOMB.PR"],
            "date": ["2026-01-15", "2026-01-16", "2026-01-17"],
            "type": ["FEE", "UNKNOWN", "DEPOSIT"],
            "amount_display": [-10.0, 900.0, 5000.0],
        }
    )

    assert income_total(noise) == 0.0
    assert income_frame(noise).empty


def test_a_negative_adjustment_reduces_the_period_it_falls_in() -> None:
    frame = income_frame(TX, freq="M")
    march = frame[frame["date"] == pd.Timestamp("2026-03-01")]

    assert march["income"].iloc[0] == pytest.approx(250.0 - 3.0)


def test_an_unknown_frequency_is_rejected() -> None:
    with pytest.raises(ValueError, match="W"):
        income_frame(TX, freq="W")


def test_an_empty_ledger_yields_an_empty_typed_frame() -> None:
    frame = income_frame(pd.DataFrame(columns=TX.columns))

    assert frame.empty
    assert list(frame.columns) == ["date", "key", "income"]
    assert income_total(pd.DataFrame(columns=TX.columns)) == 0.0


def test_a_ledger_without_income_yields_no_rows() -> None:
    only_buys = TX[TX["type"] == "BUY"]

    assert income_frame(only_buys).empty
    assert income_total(only_buys) == 0.0


def test_the_amount_column_is_selectable() -> None:
    frame = TX.rename(columns={"amount_display": "amount"})

    assert income_total(frame, amount_col="amount") == pytest.approx(597.0)


MIXED = pd.DataFrame(
    {
        "asset_id": [1, 2],
        "asset_class": ["stock", "bond"],
        "date": ["2026-09-07", "2026-09-10"],
        "type": ["DIVIDEND", "INTEREST"],
        "currency": ["CZK", "EUR"],
        "amount": [250.0, 4.0],
    }
)

RATES = pd.DataFrame(
    {
        "date": ["2026-09-07", "2026-09-10"],
        "base": ["EUR", "EUR"],
        "quote": ["CZK", "CZK"],
        "rate": [25.0, 20.0],
        "source": ["ecb", "ecb"],
    }
)


def test_mixed_currency_income_converts_at_each_transaction_date() -> None:
    # 250 CZK on the 25.0 day is 10 EUR; the 20.0 day would make it 12.5, so a
    # frame converted at today's rate would report the wrong month.
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "EUR")

    frame = income_frame(convert_at_date(MIXED, matrix), freq="M")

    assert frame["income"].iloc[0] == pytest.approx(14.0)


def test_a_missing_rate_raises_before_income_is_counted() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(pd.DataFrame(columns=RATES.columns), grid, "EUR")

    with pytest.raises(MissingFx, match="CZK"):
        income_frame(convert_at_date(MIXED, matrix), freq="M")
