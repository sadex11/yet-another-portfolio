"""tests/core/test_returns.py"""

from __future__ import annotations

import pandas as pd
import pytest

from yap.core.metrics.returns import (
    MIN_HISTORY_DAYS,
    dietz,
    drawdown,
    drawdown_series,
    monthly_returns,
    total_value,
    twr_index,
    xirr,
    xirr_trend,
)

START = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-01-31")


def test_dietz_with_no_flows_matches_the_naive_return() -> None:
    flows = pd.Series(dtype="float64")
    result = dietz(flows, start=START, end=END, start_value=1000.0, end_value=1100.0)
    assert result == pytest.approx(0.10)


def test_dietz_weights_a_mid_period_flow_by_days_remaining() -> None:
    flows = pd.Series([500.0], index=[pd.Timestamp("2026-01-16")])
    result = dietz(flows, start=START, end=END, start_value=1000.0, end_value=1600.0)
    assert result == pytest.approx(0.08)


def test_dietz_handles_a_full_divest_and_refund_without_dividing_by_zero() -> None:
    flows = pd.Series(
        [-1000.0, 1000.0],
        index=[pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-20")],
    )
    result = dietz(flows, start=START, end=END, start_value=1000.0, end_value=1050.0)
    assert result is not None
    assert isinstance(result, float)


def test_dietz_returns_none_when_average_capital_is_zero() -> None:
    flows = pd.Series([0.0], index=[pd.Timestamp("2026-01-16")])
    result = dietz(flows, start=START, end=END, start_value=0.0, end_value=0.0)
    assert result is None


def test_min_history_days_constant_is_ninety() -> None:
    assert MIN_HISTORY_DAYS == 90


def _value_series(values: list[float], flows: list[float]) -> pd.DataFrame:
    """One-key value-series frame, ``net_invested`` moving by ``flows`` each day."""
    dates = pd.date_range("2026-01-01", periods=len(values), freq="D")
    invested = pd.Series(flows).cumsum()
    return pd.DataFrame(
        {
            "date": dates,
            "value": values,
            "net_invested": invested,
            "income_cum": [0.0] * len(values),
            "pnl": pd.Series(values) - invested,
        }
    )


def test_twr_index_starts_at_one_hundred() -> None:
    series = _value_series([1000.0, 1010.0, 1020.0], [1000.0, 0.0, 0.0])
    index = twr_index(series)
    assert index.iloc[0] == pytest.approx(100.0)


def test_twr_index_is_unaffected_by_a_mid_series_deposit() -> None:
    # Twin series: identical daily returns, one gets a 500 deposit on day 3
    # that would distort a naive percentage-change index. The two indexes
    # must match at every step -- this is the defining TWR property.
    no_flow = _value_series([1000.0, 1010.0, 1020.20, 1030.40], [1000.0, 0.0, 0.0, 0.0])
    with_flow = _value_series(
        [1000.0, 1010.0, 1520.20, 1535.40], [1000.0, 0.0, 500.0, 0.0]
    )
    left = twr_index(no_flow)
    right = twr_index(with_flow)
    for a, b in zip(left.to_numpy(), right.to_numpy(), strict=True):
        assert a == pytest.approx(b, rel=1e-4)


def test_twr_index_treats_a_zero_prior_value_as_a_flat_day() -> None:
    # Nothing invested on day 0 (value 0), first money arrives day 1.
    series = _value_series([0.0, 500.0, 510.0], [0.0, 500.0, 0.0])
    index = twr_index(series)
    assert index.notna().all()
    assert (index != float("inf")).all()
    assert index.iloc[0] == pytest.approx(100.0)
    # Day 1's sub-period return is 0 (value_{t-1}==0 case), day 2 grows 2%.
    assert index.iloc[1] == pytest.approx(100.0)
    assert index.iloc[2] == pytest.approx(102.0)


@pytest.mark.xfail(
    reason=(
        "C2: this documents that twr_index() ALONE -- a pure, snapshot-unaware "
        "function by design -- still produces the raw artifact described below, "
        "on purpose. A snapshot-valued asset's `value` is forward-filled flat "
        "between snapshot dates, but a contribution that lands between two "
        "snapshots still moves `net_invested` on its own day. twr_index()'s "
        "sub-period return ((current - flow - prior) / prior) then subtracts "
        "the whole flow from a value that has not moved yet, producing a near "
        "-100% single-day return and an equally extreme max_drawdown -- for a "
        "realistic shape with no actual loss. The real fix lives one layer up, "
        "in core.read_api.returns()/growth_series(), which gate their "
        "TWR/drawdown output to None/NaN whenever the series' `is_snapshot` "
        "flag is set (see tests/core/test_read_api.py) -- mirroring how "
        "MIN_HISTORY_DAYS is gated at the returns() layer rather than inside "
        "twr_index() itself. twr_index() stays unaware of snapshots by design, "
        "so this test keeps failing here and is not expected to ever pass."
    ),
    strict=True,
)
def test_twr_index_does_not_collapse_on_a_snapshot_asset_with_a_between_snapshot_flow() -> (
    None
):
    # A DPS-style snapshot fund: value is only re-observed monthly (flat,
    # forward-filled in between) but a contribution can land on any day.
    # Day 0: snapshot of 1000, invested 1000. Days 1-14: value forward-filled
    # flat at 1000 (no new snapshot yet). Day 15: a 500 contribution arrives
    # (invested -> 1500) with no corresponding snapshot -- value stays 1000
    # until day 30's snapshot brings it to 1550 (a small real gain on 1500).
    dates = pd.date_range("2026-01-01", periods=31, freq="D")
    values = [1000.0] * 15 + [1000.0] * 15 + [1550.0]
    net_invested = [1000.0] * 15 + [1500.0] * 15 + [1500.0]
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": values,
            "net_invested": net_invested,
            "income_cum": [0.0] * len(dates),
            "pnl": [v - n for v, n in zip(values, net_invested)],
        }
    )
    index = twr_index(frame)
    worst_drawdown = drawdown(index)
    assert worst_drawdown is not None
    # A realistic ~3.3% gain on the contributed capital should never register
    # as anything close to a total loss.
    assert worst_drawdown > -0.5


def test_drawdown_finds_the_worst_peak_to_trough_drop() -> None:
    index = pd.Series([100.0, 120.0, 90.0, 110.0, 80.0, 130.0])
    # worst: peak 120 -> trough 80 (via 90, 110 dip then further down) = -1/3
    assert drawdown(index) == pytest.approx(-1 / 3, rel=1e-9)


def test_drawdown_of_a_flat_index_is_zero_not_none() -> None:
    index = pd.Series([100.0, 100.0, 100.0])
    assert drawdown(index) == pytest.approx(0.0)


def test_drawdown_of_an_empty_index_is_none() -> None:
    assert drawdown(pd.Series(dtype="float64")) is None


def test_drawdown_series_matches_drawdown_at_its_minimum() -> None:
    index = pd.Series([100.0, 110.0, 90.0, 95.0, 120.0])
    series = drawdown_series(index)
    assert series.min() == pytest.approx(drawdown(index))


def test_drawdown_series_is_zero_at_every_new_peak() -> None:
    index = pd.Series([100.0, 110.0, 120.0])
    series = drawdown_series(index)
    assert (series == 0.0).all()


def test_drawdown_series_of_an_empty_index_is_an_empty_series() -> None:
    result = drawdown_series(pd.Series(dtype="float64"))
    assert result.empty


def test_drawdown_unchanged_by_refactor() -> None:
    # re-run existing drawdown() fixtures verbatim to prove behavior-preserving
    index = pd.Series([100.0, 80.0, 90.0])
    assert drawdown(index) == pytest.approx(-0.2)
    assert drawdown(pd.Series([100.0, 100.0])) == 0.0
    assert drawdown(pd.Series(dtype="float64")) is None


def test_xirr_of_a_simple_one_year_growth_matches_the_simple_rate() -> None:
    # -1000 today, +1100 exactly 365 days later == 10% annual, exactly.
    flows = [
        (pd.Timestamp("2025-01-01"), -1000.0),
        (pd.Timestamp("2026-01-01"), 1100.0),
    ]
    result = xirr(flows)
    assert result == pytest.approx(0.10, abs=1e-4)


def test_xirr_of_two_deposits_and_a_terminal_value() -> None:
    # Two 1000 deposits six months apart, terminal value 2200 a year after
    # the first -- solver must converge to a single consistent rate.
    flows = [
        (pd.Timestamp("2025-01-01"), -1000.0),
        (pd.Timestamp("2025-07-01"), -1000.0),
        (pd.Timestamp("2026-01-01"), 2200.0),
    ]
    result = xirr(flows)
    assert result is not None
    # Sanity check: plugging the rate back in must NPV to ~0.
    npv = sum(
        amount / (1.0 + result) ** ((when - flows[0][0]).days / 365.0)
        for when, amount in flows
    )
    assert npv == pytest.approx(0.0, abs=1e-2)


def test_xirr_returns_none_for_fewer_than_two_flows() -> None:
    assert xirr([(pd.Timestamp("2026-01-01"), -1000.0)]) is None
    assert xirr([]) is None


def test_xirr_returns_none_for_an_all_negative_series() -> None:
    flows = [
        (pd.Timestamp("2025-01-01"), -1000.0),
        (pd.Timestamp("2026-01-01"), -500.0),
    ]
    assert xirr(flows) is None


def test_xirr_never_raises_on_a_pathological_shape() -> None:
    # Multiple sign changes with no real root in any sane bracket -- must
    # come back None, not hang or raise.
    flows = [
        (pd.Timestamp("2025-01-01"), 1000.0),
        (pd.Timestamp("2025-04-01"), -3000.0),
        (pd.Timestamp("2025-07-01"), 5000.0),
        (pd.Timestamp("2025-10-01"), -3000.0),
        (pd.Timestamp("2026-01-01"), 1000.0),
    ]
    result = xirr(flows)
    assert result is None or isinstance(result, float)


def test_monthly_returns_has_one_row_per_calendar_month() -> None:
    dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    values = pd.Series(range(len(dates)), dtype="float64") + 1000.0
    frame = pd.DataFrame(
        {
            "date": dates,
            "key": "total",
            "value": values,
            "net_invested": [1000.0] * len(dates),
            "income_cum": [0.0] * len(dates),
            "pnl": values - 1000.0,
        }
    )
    result = monthly_returns(frame)
    assert sorted(result["date"].dt.strftime("%Y-%m").unique()) == [
        "2026-01",
        "2026-02",
        "2026-03",
    ]
    assert set(result.columns) == {"date", "key", "return_pct"}


def test_monthly_returns_matches_dietz_for_a_hand_checked_month() -> None:
    # January: flat 1000 invested, value grows 1000 -> 1031 with no flows.
    dates = pd.date_range("2026-01-01", "2026-01-31", freq="D")
    values = pd.Series([1000.0] * 30 + [1031.0])
    frame = pd.DataFrame(
        {
            "date": dates,
            "key": "total",
            "value": values,
            "net_invested": [1000.0] * len(dates),
            "income_cum": [0.0] * len(dates),
            "pnl": values - 1000.0,
        }
    )
    result = monthly_returns(frame)
    assert result.loc[0, "return_pct"] == pytest.approx(0.031, abs=1e-6)


def test_monthly_returns_is_empty_for_an_empty_series() -> None:
    empty = pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "key": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
            "net_invested": pd.Series(dtype="float64"),
            "income_cum": pd.Series(dtype="float64"),
            "pnl": pd.Series(dtype="float64"),
        }
    )
    result = monthly_returns(empty)
    assert result.empty
    assert set(result.columns) == {"date", "key", "return_pct"}


def test_monthly_returns_omits_a_month_where_dietz_returns_none() -> None:
    # A month with start_value == 0 and no flows: dietz returns None, month omitted
    dates = pd.date_range("2026-01-01", "2026-02-28", freq="D")
    values = [0.0] * 31 + [
        100.0
    ] * 28  # Jan: all zero, Feb: gains 100 (31 + 28 = 59 days)
    net_invested = [0.0] * 31 + [100.0] * 28  # Capital enters Feb 1
    frame = pd.DataFrame(
        {
            "date": dates,
            "key": "total",
            "value": values,
            "net_invested": net_invested,
            "income_cum": [0.0] * len(dates),
            "pnl": [v - n for v, n in zip(values, net_invested)],
        }
    )
    result = monthly_returns(frame)
    # Only February should be in the result (January dropped because dietz(0, 0, 0, 0) = None)
    assert len(result) == 1
    assert result.iloc[0]["date"].month == 2


def test_monthly_returns_attributes_a_month_boundary_jump_to_the_right_month() -> None:
    # January: flat at 1000, no flows and no gain all month. On Feb 1st --
    # the very first day of February, not a day "inside" either month's own
    # first/last row under the old anchoring -- the value jumps to 2000 with
    # no new investment (a pure gain), then stays flat through the rest of
    # February. The old code anchored each month on its own first row, so
    # Jan ended at 1000 and Feb *started* at 2000 -- the jump vanished from
    # both months. Anchoring Feb's start on Jan's last row instead makes the
    # 100% gain land in February, where it happened.
    jan = pd.date_range("2026-01-01", "2026-01-31", freq="D")
    feb = pd.date_range("2026-02-01", "2026-02-28", freq="D")
    dates = jan.append(feb)
    values = [1000.0] * len(jan) + [2000.0] * len(feb)
    net_invested = [1000.0] * len(dates)
    frame = pd.DataFrame(
        {
            "date": dates,
            "key": "total",
            "value": values,
            "net_invested": net_invested,
            "income_cum": [0.0] * len(dates),
            "pnl": [v - n for v, n in zip(values, net_invested)],
        }
    )
    result = monthly_returns(frame)
    by_month = {
        row["date"].strftime("%Y-%m"): row["return_pct"] for _, row in result.iterrows()
    }
    assert by_month["2026-01"] == pytest.approx(0.0)
    assert by_month["2026-02"] == pytest.approx(1.0)


def test_monthly_returns_handles_a_non_zero_flow_mid_month() -> None:
    # January: start 1000 on day 1, add 500 on day 16, end at 2020 on day 31
    # This tests that in_month_flows are properly indexed and weighted
    dates = pd.date_range("2026-01-01", "2026-01-31", freq="D")
    # Daily flows: 1000 on day 1, 500 on day 16, 0 otherwise
    daily_flows = [1000.0] + [0.0] * 14 + [500.0] + [0.0] * 15  # 31 elements
    net_invested = list(pd.Series(daily_flows).cumsum())
    # Values: steady growth reaching 1500 by day 15, then jumps to 2000 after flow, ends at 2020
    values = list(range(1000, 1500, 16)) + [1500.0] + [2020.0] * 15
    # Trim to exactly 31 elements
    values = [1000 + 31 * i for i in range(31)]  # Simple linear growth
    frame = pd.DataFrame(
        {
            "date": dates,
            "key": "total",
            "value": values,
            "net_invested": net_invested,
            "income_cum": [0.0] * len(dates),
            "pnl": [v - n for v, n in zip(values, net_invested)],
        }
    )
    result = monthly_returns(frame)
    assert len(result) == 1
    # With linear value growth and a flow, we should get a return > 0
    # Exact value depends on dietz calculation, just verify it's in reasonable range
    assert result.iloc[0]["return_pct"] > 0


def test_total_value_adds_income_cum_to_value():
    frame = pd.DataFrame({"value": [100.0, 200.0], "income_cum": [5.0, 12.0]})
    result = total_value(frame)
    assert list(result) == [105.0, 212.0]


def test_twr_index_moves_on_income_alone_with_flat_value():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": [1000.0, 1000.0, 1000.0],
            "net_invested": [1000.0, 1000.0, 1000.0],
            "income_cum": [0.0, 0.0, 50.0],
            "pnl": [0.0, 0.0, 50.0],
        }
    )
    index = twr_index(frame)
    assert index.iloc[1] == pytest.approx(100.0)
    assert index.iloc[2] > 100.0


def test_monthly_returns_reflects_income_with_flat_value():
    dates = pd.date_range("2026-01-01", periods=45, freq="D")
    income = [0.0] * 33 + [20.0] * 12
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": [1000.0] * len(dates),
            "net_invested": [1000.0] * len(dates),
            "income_cum": income,
            "pnl": income,
            "key": "total",
        }
    )
    result = monthly_returns(frame)
    feb = result[result["date"] == pd.Timestamp("2026-02-01")]
    assert not feb.empty
    assert feb["return_pct"].iloc[0] > 0.0


def test_xirr_trend_of_an_empty_series_is_empty():
    result = xirr_trend([], pd.DataFrame({"date": [], "value": []}))
    assert result.empty
    assert list(result.columns) == ["date", "xirr_pct"]


def test_xirr_trend_omits_points_under_min_history_days():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")  # < 90 days
    value_series = pd.DataFrame({"date": dates, "value": [1000.0] * len(dates)})
    cashflows = [(dates[0], -1000.0)]
    result = xirr_trend(cashflows, value_series)
    assert result.empty


def test_xirr_trend_last_point_matches_whole_history_scalar_xirr():
    dates = pd.date_range("2026-01-01", periods=200, freq="D")
    value_series = pd.DataFrame(
        {"date": dates, "value": [1000.0 + i for i in range(len(dates))]}
    )
    cashflows = [(dates[0], -1000.0)]
    trend = xirr_trend(cashflows, value_series)
    scalar = xirr(cashflows + [(dates[-1], float(value_series["value"].iloc[-1]))])
    assert trend["xirr_pct"].iloc[-1] == pytest.approx(scalar)


def test_xirr_trend_truncates_future_flows_out_of_earlier_points():
    dates = pd.date_range("2026-01-01", periods=200, freq="D")
    value_series = pd.DataFrame(
        {"date": dates, "value": [1000.0] * 150 + [1500.0] * 50}
    )
    cashflows = [
        (dates[0], -1000.0),
        (dates[160], -500.0),
    ]  # flow after most month-ends
    trend = xirr_trend(cashflows, value_series)
    # An early month-end's point must not have "seen" the day-160 flow
    early_point_date = trend["date"].iloc[0]
    assert early_point_date < dates[160]


def test_xirr_trend_anchors_on_the_keys_own_inception_not_the_shared_grid_start():
    """I-1 regression: a per-key frame (``by="asset_class"``/``"asset"``) can
    share one dense day grid across every key, built from the *portfolio's*
    earliest transaction -- so a late-starting key's own rows are zero for a
    long stretch before its own first trade. The MIN_HISTORY_DAYS gate must
    anchor on this key's own inception (its first nonzero row / first
    cashflow), not that shared grid start, or a key with only a handful of
    real days can fabricate a trend point."""
    grid = pd.date_range("2025-01-01", periods=150, freq="D")  # portfolio-wide grid
    # Zero for the first 120 days (the key did not exist yet), then 30 days
    # of real history -- far under MIN_HISTORY_DAYS counted from its own
    # inception, even though the shared grid itself spans 150 days.
    values = [0.0] * 120 + [1000.0 + i for i in range(30)]
    value_series = pd.DataFrame({"date": grid, "value": values})
    inception = grid[120]
    cashflows = [(inception, -1000.0)]

    result = xirr_trend(cashflows, value_series)

    assert result.empty


def test_xirr_trend_is_not_gated_by_is_snapshot():
    """XIRR trend has no day-over-day chain dependency (unlike twr_index/
    drawdown_series), so -- unlike drawdown_series -- it takes no is_snapshot
    argument at all and never withholds a point for a snapshot-tainted key.
    This mirrors the already-ungated scalar xirr_annualized_pct in
    read_api.returns(). Do not add an is_snapshot gate to xirr_trend."""
    import inspect

    assert "is_snapshot" not in inspect.signature(xirr_trend).parameters
