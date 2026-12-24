"""FX applied at read time: a per-day multiplier matrix, never a silent zero."""

import pandas as pd
import pytest

from yap.core.metrics.fx_matrix import (
    MissingFx,
    convert_at_date,
    daily_grid,
    ffill_onto,
    to_display_matrix,
)

RATES = pd.DataFrame(
    {
        "date": ["2026-09-07", "2026-09-07", "2026-09-10", "2026-09-10"],
        "base": ["EUR", "EUR", "EUR", "EUR"],
        "quote": ["CZK", "USD", "CZK", "USD"],
        "rate": [25.0, 1.10, 25.2, 1.12],
        "source": ["ecb"] * 4,
    }
)


def test_daily_grid_is_every_calendar_day_inclusive() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")

    assert list(grid.strftime("%Y-%m-%d")) == [
        "2026-09-07",
        "2026-09-08",
        "2026-09-09",
        "2026-09-10",
    ]
    assert grid.name == "date"


def test_daily_grid_rejects_a_backwards_range() -> None:
    with pytest.raises(ValueError, match="before"):
        daily_grid("2026-09-10", "2026-09-07")


def test_the_matrix_holds_multipliers_into_the_display_currency() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")

    matrix = to_display_matrix(RATES, grid, "CZK")

    assert set(matrix.columns) == {"EUR", "CZK", "USD"}
    assert matrix.loc[pd.Timestamp("2026-09-07"), "EUR"] == pytest.approx(25.0)
    assert matrix.loc[pd.Timestamp("2026-09-07"), "CZK"] == pytest.approx(1.0)
    assert matrix.loc[pd.Timestamp("2026-09-07"), "USD"] == pytest.approx(25.0 / 1.10)
    assert matrix.loc[pd.Timestamp("2026-09-10"), "USD"] == pytest.approx(25.2 / 1.12)


def test_weekends_carry_the_last_known_rate_forward() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")

    matrix = to_display_matrix(RATES, grid, "CZK")

    assert matrix.loc[pd.Timestamp("2026-09-08"), "EUR"] == pytest.approx(25.0)
    assert matrix.loc[pd.Timestamp("2026-09-09"), "EUR"] == pytest.approx(25.0)


def test_eur_display_needs_no_rate_at_all() -> None:
    grid = daily_grid("2026-09-07", "2026-09-08")

    matrix = to_display_matrix(pd.DataFrame(columns=RATES.columns), grid, "EUR")

    assert list(matrix.columns) == ["EUR"]
    assert matrix["EUR"].tolist() == [1.0, 1.0]


def test_a_display_currency_with_no_rates_raises_missing_fx() -> None:
    grid = daily_grid("2026-09-07", "2026-09-08")

    with pytest.raises(MissingFx) as excinfo:
        to_display_matrix(RATES, grid, "PLN")

    assert excinfo.value.missing == [("PLN", "2026-09-07")]


def test_rates_quoted_against_another_base_are_rejected() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    mixed = pd.concat(
        [
            RATES,
            pd.DataFrame(
                {
                    "date": ["2026-09-07"],
                    "base": ["GBP"],
                    "quote": ["USD"],
                    "rate": [1.30],
                    "source": ["ecb"],
                }
            ),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="quoted against EUR"):
        to_display_matrix(mixed, grid, "CZK")


def test_dates_before_the_first_rate_stay_missing() -> None:
    grid = daily_grid("2026-09-05", "2026-09-07")

    matrix = to_display_matrix(RATES, grid, "CZK")

    assert pd.isna(matrix.loc[pd.Timestamp("2026-09-05"), "USD"])
    assert matrix.loc[pd.Timestamp("2026-09-07"), "USD"] == pytest.approx(25.0 / 1.10)


def test_ffill_onto_carries_values_forward_but_never_backwards() -> None:
    grid = daily_grid("2026-09-05", "2026-09-09")
    frame = pd.DataFrame(
        {"a": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2026-09-04", "2026-09-08"], name="date"),
    )

    spread = ffill_onto(frame, grid)

    assert list(spread.index) == list(grid)
    # The 4th is outside the grid but still seeds the days that follow it.
    assert spread["a"].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0]


def test_ffill_onto_leaves_days_before_the_first_value_missing() -> None:
    grid = daily_grid("2026-09-05", "2026-09-07")
    frame = pd.DataFrame(
        {"a": [3.0]}, index=pd.DatetimeIndex(["2026-09-06"], name="date")
    )

    spread = ffill_onto(frame, grid)

    assert pd.isna(spread.loc[pd.Timestamp("2026-09-05"), "a"])
    assert spread.loc[pd.Timestamp("2026-09-07"), "a"] == pytest.approx(3.0)


def test_convert_at_date_multiplies_row_by_row() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(
        {
            "date": ["2026-09-07", "2026-09-10", "2026-09-08"],
            "currency": ["EUR", "USD", "CZK"],
            "amount": [10.0, 100.0, 5.0],
        }
    )

    converted = convert_at_date(frame, matrix)

    assert converted["amount_display"].tolist() == [
        pytest.approx(250.0),
        pytest.approx(100.0 * 25.2 / 1.12),
        pytest.approx(5.0),
    ]
    # The input frame is not mutated.
    assert "amount_display" not in frame.columns


def test_a_currency_outside_the_matrix_raises_with_its_first_date() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(
        {
            "date": ["2026-09-10", "2026-09-08"],
            "currency": ["PLN", "PLN"],
            "amount": [1.0, 2.0],
        }
    )

    with pytest.raises(MissingFx) as excinfo:
        convert_at_date(frame, matrix)

    assert excinfo.value.missing == [("PLN", "2026-09-08")]
    assert "PLN" in str(excinfo.value)


def test_a_date_before_the_first_rate_raises_rather_than_zeroing() -> None:
    grid = daily_grid("2026-09-05", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame({"date": ["2026-09-05"], "currency": ["USD"], "amount": [1.0]})

    with pytest.raises(MissingFx):
        convert_at_date(frame, matrix)


def test_a_timezone_aware_date_column_is_rejected() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(
        {
            "date": ["2026-09-07T00:00:00+02:00"],
            "currency": ["EUR"],
            "amount": [1.0],
        }
    )

    with pytest.raises(ValueError, match="timezone-naive"):
        convert_at_date(frame, matrix)


def test_a_null_date_is_rejected() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(
        {
            "date": ["2026-09-07", None],
            "currency": ["EUR", "EUR"],
            "amount": [1.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="null date"):
        convert_at_date(frame, matrix)


def test_an_unrecorded_amount_stays_unrecorded() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(
        {
            "date": ["2026-09-07", "2026-09-07"],
            "currency": ["EUR", "EUR"],
            "amount": [float("nan"), 2.0],
        }
    )

    converted = convert_at_date(frame, matrix)

    assert pd.isna(converted["amount_display"].iloc[0])
    assert converted["amount_display"].iloc[1] == pytest.approx(50.0)


def test_a_misnamed_column_raises_even_on_an_empty_frame() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(columns=["day", "currency", "amount"])

    with pytest.raises(KeyError, match="date"):
        convert_at_date(frame, matrix)


def test_converting_an_empty_frame_returns_an_empty_frame() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame(columns=["date", "currency", "amount"])

    converted = convert_at_date(frame, matrix)

    assert converted.empty
    assert "amount_display" in converted.columns


def test_the_column_names_are_configurable() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    matrix = to_display_matrix(RATES, grid, "CZK")
    frame = pd.DataFrame({"day": ["2026-09-07"], "ccy": ["EUR"], "close": [2.0]})

    converted = convert_at_date(
        frame,
        matrix,
        value_col="close",
        date_col="day",
        currency_col="ccy",
        out_col="close_display",
    )

    assert converted["close_display"].tolist() == [pytest.approx(50.0)]


def test_converting_out_and_back_returns_the_original_amount() -> None:
    grid = daily_grid("2026-09-07", "2026-09-10")
    frame = pd.DataFrame(
        {"date": ["2026-09-10"], "currency": ["EUR"], "amount": [123.45]}
    )

    in_czk = convert_at_date(frame, to_display_matrix(RATES, grid, "CZK"))
    in_usd = convert_at_date(
        in_czk.assign(currency="CZK", amount=in_czk["amount_display"]),
        to_display_matrix(RATES, grid, "USD"),
    )
    back = convert_at_date(
        in_usd.assign(currency="USD", amount=in_usd["amount_display"]),
        to_display_matrix(RATES, grid, "EUR"),
    )

    assert in_czk["amount_display"].tolist() == [pytest.approx(123.45 * 25.2)]
    assert in_usd["amount_display"].tolist() == [pytest.approx(123.45 * 1.12)]
    assert back["amount_display"].tolist() == [pytest.approx(123.45)]
