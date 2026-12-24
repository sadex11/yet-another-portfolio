"""Time-aware portfolio return metrics: Dietz, TWR, XIRR, drawdown, monthly.

Every function here is pure -- frames and values in, a float (or ``None``
when undefined) or a frame out. Nothing raises on a degenerate input: a
zero denominator, a non-convergent solver or too little history all return
``None``, the same contract :func:`yap.core.metrics.positions.pnl_pct`
already uses for "nothing to divide by".

Sign convention: an external "flow" is signed the same way
:data:`yap.core.models.INVESTED_TYPES` already is inside
``net_invested`` -- money moving *into* the portfolio (a BUY, a fee, a
principal top-up) is positive, money moving out (a SELL, a withdrawal-style
repayment) is negative. Income is never a flow: a distribution does not move
``net_invested`` and is not time-weighted like a contribution. Instead every
return in this module is measured against :func:`total_value` (``value +
income_cum``), not ``value`` alone -- a payout is reflected in the numerator
the same day it lands, exactly as ``pnl = value - net_invested + income_cum``
already treats it elsewhere in the app.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd

#: Below this many days of history, an annualised rate (XIRR, TWR-annualized)
#: is not a number anyone should read as a yearly rate -- withheld as ``None``
#: rather than shown distorted. A plain (non-annualized) Dietz return or TWR
#: growth-of-1 chart has no such guard.
MIN_HISTORY_DAYS: int = 90


def total_value(value_series: pd.DataFrame) -> pd.Series:
    """``value`` plus its accumulated income (``income_cum``).

    Every return metric in this module measures against this total, not
    ``value`` alone -- matching the ``pnl = value - net_invested +
    income_cum`` identity the rest of the app already uses. A payout is
    reflected the same day it lands; it is never treated as a flow (it does
    not move ``net_invested`` and is not time-weighted like a contribution).
    """
    return value_series["value"].astype("float64") + value_series["income_cum"].astype(
        "float64"
    )


def dietz(
    flows: pd.Series,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    start_value: float,
    end_value: float,
) -> float | None:
    """Modified Dietz return over ``(start, end]``.

    ``flows`` is indexed by the day each external flow happened -- every
    entry must fall strictly inside ``(start, end]`` (the caller filters);
    values follow the "into the portfolio is positive" convention described
    at module level. An empty series means no flows occurred in the window,
    and the return degenerates to the naive ``(end_value - start_value) /
    start_value``.

    Returns ``None`` when ``start_value`` is zero and there are no flows (no
    naive return is defined), or when the flow-weighted ``average_capital``
    is zero -- there was nothing to measure a return against, most commonly
    a same-window full round trip that nets to no capital at any point.
    """
    if flows.empty:
        return None if start_value == 0 else (end_value - start_value) / start_value

    span_days = (end - start).days
    net_flow = float(flows.sum())
    gain = end_value - start_value - net_flow

    if span_days <= 0:
        weight = np.zeros(len(flows), dtype="float64")
    else:
        flow_dates = cast(pd.DatetimeIndex, flows.index).to_numpy()
        days_remaining = (
            (end.to_datetime64() - flow_dates)
            .astype("timedelta64[D]")
            .astype("float64")
        )
        weight = days_remaining / span_days

    average_capital = start_value + float((flows.to_numpy() * weight).sum())
    if average_capital == 0:
        return None
    return gain / average_capital


def twr_index(value_series: pd.DataFrame) -> pd.Series:
    """Daily chain-linked time-weighted return index, base 100.

    ``value_series`` is one key's worth of the frame
    :func:`yap.core.read_api.value_series` already produces --
    ``date``, ``value``, ``net_invested`` (``income_cum``/``pnl`` are
    accepted but unused). The external flow on day ``t`` is the day-over-day
    change in ``net_invested`` (the same convention as :func:`dietz`: an
    increase is capital moving in).

    A day where yesterday's value was zero (nothing invested yet, or a full
    round trip to zero) contributes a flat sub-period return of ``0`` rather
    than dividing by zero -- the index simply does not move until real
    capital is behind it again.

    Returned series shares ``value_series``'s row order (assumed already
    sorted by date, as every ``read_api`` series is) and length; the first
    row is always ``100.0``.
    """
    frame = value_series.sort_values("date", kind="stable").reset_index(drop=True)
    values = total_value(frame).to_numpy()
    flows = frame["net_invested"].astype("float64").diff().fillna(0.0).to_numpy()

    sub_returns = pd.Series(0.0, index=frame.index, dtype="float64")
    prior = values[:-1]
    current = values[1:]
    flow = flows[1:]
    safe = prior != 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        sub_returns.iloc[1:] = pd.Series(
            (current - flow - prior) / prior, index=frame.index[1:]
        ).where(safe, 0.0)

    return (100.0 * (1.0 + sub_returns).cumprod()).rename("index")


def drawdown_series(index: pd.Series) -> pd.Series:
    """Peak-to-trough drop of ``index`` at every point, as a negative fraction.

    Same running-max definition :func:`drawdown` reduces to its worst value
    -- this returns the full curve instead. A ``NaN`` in ``index`` (e.g. a
    snapshot-tainted stretch, see the caller's own gating) propagates as
    ``NaN`` in the same position -- never fabricated as a flat line.
    """
    if index.empty:
        return pd.Series(dtype="float64", name="drawdown")
    running_max = index.cummax()
    return ((index - running_max) / running_max).rename("drawdown")


def drawdown(index: pd.Series) -> float | None:
    """Worst peak-to-trough drop of ``index``, as a negative fraction.

    ``None`` only for an empty series -- a flat or ever-rising index is a
    real, valid answer of ``0.0``, not an undefined one.
    """
    if index.empty:
        return None
    return float(drawdown_series(index).min())


_XIRR_MAX_NEWTON_ITER = 50
_XIRR_MAX_BISECT_ITER = 200
_XIRR_TOLERANCE = 1e-7
_XIRR_BRACKET = (-0.999999, 100.0)  # rate must exceed -100% and is capped at 10,000%/yr


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float | None:
    """Money-weighted annual rate solving ``sum(cf / (1+r)^(days/365)) == 0``.

    ``cashflows`` is every external flow from the investor's own perspective
    (opposite the "into the portfolio is positive" convention used by
    :func:`dietz` and :func:`twr_index`) -- a BUY or deposit is negative
    (cash leaving the investor's pocket), and a SELL, withdrawal, or terminal
    value is positive (cash returning to the investor). Order does not matter.
    Returns ``None`` when fewer than two non-zero flows exist, all flows share
    one sign (no IRR is mathematically defined), or the solver fails to
    bracket/converge on a root within its bounded iteration budget -- never
    raises.
    """
    flows = [(when, amount) for when, amount in cashflows if amount != 0.0]
    if len(flows) < 2:
        return None
    if all(amount > 0 for _, amount in flows) or all(amount < 0 for _, amount in flows):
        return None

    base = min(when for when, _ in flows)
    days = np.array([(when - base).days for when, _ in flows], dtype="float64")
    amounts = np.array([amount for _, amount in flows], dtype="float64")

    def npv(rate: float) -> float:
        return float((amounts / (1.0 + rate) ** (days / 365.0)).sum())

    def dnpv(rate: float) -> float:
        return float(
            (-days / 365.0 * amounts / (1.0 + rate) ** (days / 365.0 + 1.0)).sum()
        )

    rate = 0.1
    for _ in range(_XIRR_MAX_NEWTON_ITER):
        value = npv(rate)
        if abs(value) < _XIRR_TOLERANCE:
            return float(rate)
        derivative = dnpv(rate)
        if derivative == 0.0:
            break
        candidate = rate - value / derivative
        if candidate <= _XIRR_BRACKET[0]:
            break
        rate = candidate

    return _bisect_xirr(npv)


def _bisect_xirr(npv: Callable[[float], float]) -> float | None:
    """Fallback root-find over a wide, fixed bracket; ``None`` if no sign change."""
    low, high = _XIRR_BRACKET
    f_low, f_high = npv(low), npv(high)
    if f_low == 0.0:
        return low
    if f_high == 0.0:
        return high
    if (f_low > 0) == (f_high > 0):
        return None

    for _ in range(_XIRR_MAX_BISECT_ITER):
        mid = (low + high) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < _XIRR_TOLERANCE:
            return float(mid)
        if (f_mid > 0) == (f_low > 0):
            low, f_low = mid, f_mid
        else:
            high, f_high = mid, f_mid
    return float((low + high) / 2.0)


def monthly_returns(value_series: pd.DataFrame) -> pd.DataFrame:
    """One Modified Dietz return per calendar month, ``[date, key, return_pct]``.

    ``value_series`` is one key's worth of the frame :func:`dietz` and
    :func:`twr_index` already consume. Each month's window is re-anchored on
    the PREVIOUS month's last row, not that month's own first row: a flow or
    a price move landing exactly on the 1st is the move from the last day of
    the previous month to the first day of this one, and belongs to this
    month, not to neither. The very first month in the series has no
    previous month to anchor on, so it keeps its own first row as ``start``
    (there is nothing before the series began). A month whose Dietz
    denominator is undefined (see :func:`dietz`) is left out of the result
    rather than inserted as ``NaN`` -- consistent with how
    :func:`yap.core.metrics.income.income_frame` already treats
    "nothing happened" as an absent row, not a zero one.
    """
    if value_series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "return_pct": pd.Series(dtype="float64"),
            }
        )

    frame = value_series.sort_values("date", kind="stable").reset_index(drop=True)
    frame["month"] = frame["date"].dt.to_period("M")
    frame["total_value"] = total_value(frame)

    rows: list[dict[str, object]] = []
    previous_last_row: pd.Series | None = None
    for month, group in frame.groupby("month", sort=True):
        start_row = group.iloc[0] if previous_last_row is None else previous_last_row
        end_row = group.iloc[-1]

        # The window is (start_row, end_row]: when anchored on the previous
        # month's last row, that row's own net_invested has to be the first
        # entry of the diff so the day-1 flow is not silently dropped. Only
        # the two numeric columns are concatenated (not full rows) so the
        # anchor's dtype never has to survive a DataFrame transpose.
        if previous_last_row is None:
            window_dates = group["date"].reset_index(drop=True)
            window_invested = (
                group["net_invested"].astype("float64").reset_index(drop=True)
            )
        else:
            window_dates = pd.concat(
                [pd.Series([previous_last_row["date"]]), group["date"]],
                ignore_index=True,
            )
            window_invested = pd.concat(
                [
                    pd.Series([float(previous_last_row["net_invested"])]),
                    group["net_invested"].astype("float64"),
                ],
                ignore_index=True,
            )
        flows = window_invested.diff().fillna(0.0)
        if len(window_invested) > 1:
            in_month_flows = flows.iloc[1:]
            in_month_flows.index = window_dates.iloc[1:].reset_index(drop=True)
        else:
            in_month_flows = pd.Series(dtype="float64")
        result = dietz(
            in_month_flows,
            start=start_row["date"],
            end=end_row["date"],
            start_value=float(start_row["total_value"]),
            end_value=float(end_row["total_value"]),
        )
        if result is not None:
            rows.append(
                {
                    "date": cast(pd.Period, month).to_timestamp(),
                    "key": str(group.iloc[0]["key"]),
                    "return_pct": result,
                }
            )
        previous_last_row = end_row

    if not rows:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "return_pct": pd.Series(dtype="float64"),
            }
        )
    return pd.DataFrame(rows, columns=["date", "key", "return_pct"])


def xirr_trend(
    cashflows: list[tuple[pd.Timestamp, float]],
    value_series: pd.DataFrame,
) -> pd.DataFrame:
    """XIRR recomputed as of every calendar month-end, ``[date, xirr_pct]``.

    ``value_series`` is one key's worth of the frame -- only ``date`` and
    ``value`` are read (the caller is responsible for having already folded
    income into ``value`` via :func:`total_value`, matching how the scalar
    ``xirr_annualized_pct`` terminal cashflow is built). ``cashflows`` is the
    entire investor-perspective cashflow list (the same list a caller would
    pass to :func:`xirr` for the whole-history scalar figure). Each point is
    an EXPANDING window: every cashflow up to and including that month-end,
    plus a terminal cashflow of that month-end's own ``value`` -- not a
    rolling/trailing window. A month-end less than :data:`MIN_HISTORY_DAYS`
    days after THIS KEY's own inception is omitted entirely, the same way
    :func:`monthly_returns` omits an undefined month rather than inserting
    ``NaN``. "Inception" is this key's own first nonzero row, or its first
    cashflow if that comes earlier -- never ``value_series``'s raw first row,
    which can predate the key's existence: a per-key caller
    (``by="asset_class"``/``"asset"``) shares one dense day grid across every
    key, built from the *portfolio's* earliest transaction, so a
    late-starting key's own frame still opens on that shared start date with
    zeros before its own first trade. Anchoring the gate there instead of on
    the key's own inception would let a handful of days of real history clear
    the gate and emit a wildly distorted annualized figure -- the same
    per-series guarantee the scalar ``xirr_annualized_pct`` path already
    gives via its own ``days = (end_ts - start_ts).days``.

    Not gated by ``is_snapshot``: unlike :func:`twr_index`/:func:`drawdown_series`,
    XIRR has no day-over-day chain dependency -- a forward-filled snapshot
    close is still a perfectly valid terminal cashflow for money-weighted
    return purposes, the same reasoning that already leaves the scalar
    ``xirr_annualized_pct`` ungated in ``read_api.returns()``.
    """
    if value_series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "xirr_pct": pd.Series(dtype="float64"),
            }
        )

    frame = value_series.sort_values("date", kind="stable").reset_index(drop=True)
    frame["month"] = frame["date"].dt.to_period("M")
    sorted_flows = sorted(cashflows, key=lambda flow: flow[0])

    # This key's own inception, not the frame's raw first row -- see the
    # docstring above. A per-key frame can open on the shared portfolio-wide
    # grid start with zeros before this key's own first trade; the first
    # nonzero row (or the first cashflow, if earlier) is this key's real day
    # one.
    nonzero_dates = frame.loc[frame["value"] != 0.0, "date"]
    start_ts = (
        nonzero_dates.iloc[0] if not nonzero_dates.empty else frame["date"].iloc[0]
    )
    if sorted_flows:
        start_ts = min(start_ts, sorted_flows[0][0])

    rows: list[dict[str, object]] = []
    for _, group in frame.groupby("month", sort=True):
        end_row = group.iloc[-1]
        end_ts = end_row["date"]
        if (end_ts - start_ts).days < MIN_HISTORY_DAYS:
            continue
        truncated = [flow for flow in sorted_flows if flow[0] <= end_ts]
        truncated.append((end_ts, float(end_row["value"])))
        result = xirr(truncated)
        if result is not None:
            rows.append({"date": end_ts, "xirr_pct": result})

    if not rows:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "xirr_pct": pd.Series(dtype="float64"),
            }
        )
    return pd.DataFrame(rows, columns=["date", "xirr_pct"])
