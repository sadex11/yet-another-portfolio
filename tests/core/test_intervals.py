"""One interval implementation, replacing thirteen if-chains."""

from dataclasses import astuple
from datetime import date

import pandas as pd
import pytest

from yap.core.metrics.intervals import (
    Delta,
    Interval,
    interval_delta,
    ref_date,
    window,
)

AS_OF = date(2026, 9, 10)


def _series() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-09-10",
                    "2025-12-31",
                    "2026-08-10",
                    "2026-09-03",
                    "2026-09-09",
                    "2026-09-10",
                ]
            ),
            "value": [100.0, 120.0, 180.0, 190.0, 195.0, 200.0],
            "net_invested": [90.0, 100.0, 150.0, 150.0, 150.0, 160.0],
            "income_cum": [0.0, 1.0, 4.0, 4.0, 5.0, 5.0],
            "pnl": [10.0, 21.0, 34.0, 44.0, 50.0, 45.0],
        }
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")}
    )


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (Interval.D1, date(2026, 9, 9)),
        (Interval.W1, date(2026, 9, 3)),
        (Interval.M1, date(2026, 8, 10)),
        (Interval.YTD, date(2025, 12, 31)),
        (Interval.Y1, date(2025, 9, 10)),
        (Interval.ALL, None),
    ],
)
def test_ref_date(interval: Interval, expected: date | None) -> None:
    assert ref_date(AS_OF, interval) == expected


def test_one_month_back_clamps_to_the_end_of_a_shorter_month() -> None:
    assert ref_date(date(2026, 3, 31), Interval.M1) == date(2026, 2, 28)
    assert ref_date(date(2024, 3, 31), Interval.M1) == date(2024, 2, 29)
    assert ref_date(date(2026, 1, 15), Interval.M1) == date(2025, 12, 15)


def test_one_year_back_clamps_a_leap_day() -> None:
    assert ref_date(date(2024, 2, 29), Interval.Y1) == date(2023, 2, 28)


def test_ytd_on_new_years_day_is_the_last_day_of_the_year_before() -> None:
    assert ref_date(date(2026, 1, 1), Interval.YTD) == date(2025, 12, 31)


def test_interval_values_are_the_ui_labels() -> None:
    assert [member.value for member in Interval] == [
        "1D",
        "1W",
        "1M",
        "YTD",
        "1Y",
        "ALL",
    ]


def test_interval_delta_measures_between_the_two_anchors() -> None:
    delta = interval_delta(_series(), interval=Interval.D1, as_of=AS_OF)

    assert astuple(delta) == pytest.approx((195.0, 200.0, 5.0, 10.0, -5.0, 5.0 / 195.0))


def test_all_runs_from_the_first_row() -> None:
    delta = interval_delta(_series(), interval=Interval.ALL, as_of=AS_OF)

    assert delta.start == pytest.approx(100.0)
    assert delta.value_change == pytest.approx(100.0)
    assert delta.invested_change == pytest.approx(70.0)


def test_the_anchor_is_the_last_row_on_or_before_the_reference_day() -> None:
    """No row on 2026-09-04, so a 1W delta anchors on 2026-09-03."""
    delta = interval_delta(_series(), interval=Interval.W1, as_of=date(2026, 9, 10))

    assert delta.start == pytest.approx(190.0)


def test_a_series_starting_after_the_anchor_runs_from_its_first_row() -> None:
    """A 1Y anchor predates every row, so the delta falls back to row one."""
    delta = interval_delta(_series(), interval=Interval.Y1, as_of=date(2026, 8, 10))

    assert delta.start == pytest.approx(100.0)
    assert delta.end == pytest.approx(180.0)


def test_an_as_of_before_every_row_gives_a_zero_delta() -> None:
    delta = interval_delta(_series(), interval=Interval.D1, as_of="2020-01-01")

    assert delta == Delta(0.0, 0.0, 0.0, 0.0, 0.0, None)


def _dense_week() -> pd.DataFrame:
    """Thu 10th moves to Fri 11th; Sat and Sun repeat Friday's forward fill."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-09-10", "2026-09-11", "2026-09-12", "2026-09-13"]
            ),
            "value": [30.0, 31.0, 31.0, 31.0],
        }
    )


def test_a_weekend_as_of_still_measures_the_last_move() -> None:
    """Anchoring on the newest close, not on the calendar, finds Thu -> Fri."""
    newest_close = date(2026, 9, 11)

    delta = interval_delta(_dense_week(), interval=Interval.D1, as_of=newest_close)

    assert delta.start == pytest.approx(30.0)
    assert delta.end == pytest.approx(31.0)
    assert delta.value_change == pytest.approx(1.0)


def test_a_dense_frame_measured_on_saturday_honestly_reports_no_move() -> None:
    """Saturday's row *is* Friday's number, so 1D is 0 -- not a bug, a contract.

    The fix is at the call site: pass ``as_of = min(today, newest_close)``,
    which is what :func:`yap.core.read_api.newest_close` is for.
    """
    delta = interval_delta(_dense_week(), interval=Interval.D1, as_of=date(2026, 9, 12))

    assert delta.start == pytest.approx(31.0)
    assert delta.end == pytest.approx(31.0)
    assert delta.value_change == pytest.approx(0.0)


def test_a_frame_of_several_keys_is_rejected_rather_than_measured() -> None:
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-09-09", "2026-09-09", "2026-09-10", "2026-09-10"]
            ),
            "key": ["etf", "bond", "etf", "bond"],
            "value": [10.0, 5.0, 12.0, 5.0],
        }
    )

    with pytest.raises(ValueError, match="filter by key first"):
        interval_delta(series, interval=Interval.D1, as_of=AS_OF)
    with pytest.raises(ValueError, match="filter by key first"):
        window(series, interval=Interval.D1, as_of=AS_OF)


def test_a_single_key_frame_is_measured_as_one_series() -> None:
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-09-09", "2026-09-10"]),
            "key": ["total", "total"],
            "value": [10.0, 12.0],
        }
    )

    assert interval_delta(
        series, interval=Interval.D1, as_of=AS_OF
    ).value_change == pytest.approx(2.0)


def test_an_empty_series_gives_a_zero_delta() -> None:
    empty = _empty()

    assert interval_delta(empty, interval=Interval.ALL, as_of=AS_OF) == Delta(
        0.0, 0.0, 0.0, 0.0, 0.0, None
    )


def test_pct_is_none_when_the_start_is_zero() -> None:
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-09-09", "2026-09-10"]),
            "value": [0.0, 10.0],
        }
    )

    assert interval_delta(series, interval=Interval.D1, as_of=AS_OF).pct is None


def test_the_measured_column_is_selectable() -> None:
    delta = interval_delta(
        _series(), interval=Interval.D1, as_of=AS_OF, column="income_cum"
    )

    assert delta.start == pytest.approx(5.0)
    assert delta.end == pytest.approx(5.0)
    assert delta.value_change == pytest.approx(0.0)


def test_missing_optional_columns_are_treated_as_zero() -> None:
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-09-09", "2026-09-10"]),
            "value": [1.0, 2.0],
        }
    )

    delta = interval_delta(series, interval=Interval.D1, as_of=AS_OF)

    assert delta.invested_change == 0.0
    assert delta.pnl_change == 0.0


def test_window_clips_the_series_to_the_interval() -> None:
    clipped = window(_series(), interval=Interval.M1, as_of=AS_OF)

    assert list(clipped["date"].dt.strftime("%Y-%m-%d")) == [
        "2026-08-10",
        "2026-09-03",
        "2026-09-09",
        "2026-09-10",
    ]
    assert len(window(_series(), interval=Interval.ALL, as_of=AS_OF)) == 6


def test_window_starts_where_the_delta_starts() -> None:
    """The sparkline opens on the row the card measures from, not inside it."""
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-09-03", "2026-09-07", "2026-09-11"]),
            "value": [1.0, 2.0, 3.0],
        }
    )
    as_of = date(2026, 9, 11)

    clipped = window(series, interval=Interval.W1, as_of=as_of)

    assert list(clipped["value"]) == [1.0, 2.0, 3.0]
    assert clipped["value"].iloc[0] == pytest.approx(
        interval_delta(series, interval=Interval.W1, as_of=as_of).start
    )


def test_window_of_an_as_of_before_every_row_is_empty() -> None:
    assert window(_series(), interval=Interval.ALL, as_of="2020-01-01").empty


def test_window_of_an_empty_series_is_a_fresh_empty_frame() -> None:
    empty = _empty()

    clipped = window(empty, interval=Interval.ALL, as_of=AS_OF)

    assert clipped.empty
    assert clipped is not empty


def test_a_series_without_a_date_column_is_rejected() -> None:
    series = pd.DataFrame({"day": pd.to_datetime(["2026-09-10"]), "value": [1.0]})

    with pytest.raises(ValueError, match="series needs a 'date' column"):
        interval_delta(series, interval=Interval.D1, as_of=AS_OF)


def test_a_series_without_the_measured_column_is_rejected() -> None:
    series = pd.DataFrame({"date": pd.to_datetime(["2026-09-10"]), "price": [1.0]})

    with pytest.raises(ValueError, match="series has no column 'value'"):
        interval_delta(series, interval=Interval.D1, as_of=AS_OF)


def test_timezone_aware_dates_are_rejected() -> None:
    series = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-09-09", "2026-09-10"], utc=True),
            "value": [1.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="date column must be timezone-naive"):
        window(series, interval=Interval.D1, as_of=AS_OF)
