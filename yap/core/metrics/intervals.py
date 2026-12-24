"""Interval anchors and deltas — one implementation for the whole app.

The reference day is anchored on ``as_of`` (not on "today"), and ``1M`` means
one calendar month rather than thirty days, so a card on 10 September compares
against 10 August. A month or year that has no matching day (31 March minus a
month) clamps to the last day of the target month.

Both anchors are resolved against the rows that exist: the end anchor is the
last row on or before ``as_of`` and the start anchor the last row on or before
the reference day that is *strictly earlier* than the end anchor. That second
condition is what keeps a Saturday ``as_of`` from comparing Friday against
itself and reporting no movement.

Every frame here needs a ``date`` column of timezone-naive timestamps (or ISO
strings) plus the column being measured; anything else raises ``ValueError``
rather than quietly returning zeros.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import assert_never

import pandas as pd


class Interval(StrEnum):
    """The intervals the UI offers, in display order."""

    D1 = "1D"
    W1 = "1W"
    M1 = "1M"
    YTD = "YTD"
    Y1 = "1Y"
    ALL = "ALL"


@dataclass(frozen=True, slots=True)
class Delta:
    """Movement of one series between the interval anchor and ``as_of``."""

    start: float
    end: float
    value_change: float
    invested_change: float
    pnl_change: float
    pct: float | None


def ref_date(as_of: date, interval: Interval) -> date | None:
    """Return the day an interval is measured from; ``None`` for ``ALL``."""
    if interval is Interval.ALL:
        return None
    if interval is Interval.D1:
        return as_of - timedelta(days=1)
    if interval is Interval.W1:
        return as_of - timedelta(days=7)
    if interval is Interval.M1:
        year = as_of.year - 1 if as_of.month == 1 else as_of.year
        month = 12 if as_of.month == 1 else as_of.month - 1
        return _clamped(year, month, as_of.day)
    if interval is Interval.YTD:
        return date(as_of.year - 1, 12, 31)
    if interval is Interval.Y1:
        return _clamped(as_of.year - 1, as_of.month, as_of.day)
    assert_never(interval)


def interval_delta(
    series: pd.DataFrame,
    *,
    interval: Interval,
    as_of: date | str,
    column: str = "value",
) -> Delta:
    """Measure ``column`` between the interval anchor and ``as_of``.

    The end anchor is the last row on or before ``as_of``; the start anchor is
    the last row on or before ``ref_date(as_of, interval)`` that is earlier
    than the end anchor, falling back to the first row of the series when the
    reference day predates every row — which is also how ``ALL`` is measured.

    An empty series, or an ``as_of`` before every row, gives an all-zero
    ``Delta`` with ``pct`` of ``None``. ``pct`` is a fraction (0.05, not 5.0)
    of ``abs(start)``, and is ``None`` when ``start`` is 0. ``invested_change``
    and ``pnl_change`` always read ``net_invested`` and ``pnl`` whatever
    ``column`` is measured, and are 0.0 when those columns are absent.

    On a **dense** frame — one row per calendar day, closes carried forward, as
    :func:`yap.core.read_api.value_series` produces — the anchor rule
    cannot rescue a weekend: Saturday has a row, it just repeats Friday's
    number, so a 1D delta taken on Sunday is honestly 0. Anchor the card on the
    data instead of on the calendar and pass
    ``as_of = min(today, read_api.newest_close(conn))``; the 1D card then
    measures the last real move.

    One frame is one series. A frame carrying a ``key`` column with more than
    one distinct key is rejected: filter it down to the line being measured.

    Raises:
        ValueError: the frame has no ``date`` column, no ``column``,
            timezone-aware dates, or more than one ``key``.
    """
    frame = _prepared(series, column)
    anchors = _anchors(frame, interval=interval, as_of=as_of)
    if anchors is None:
        return Delta(0.0, 0.0, 0.0, 0.0, 0.0, None)

    starting = frame.iloc[anchors[0]]
    ending = frame.iloc[anchors[1]]
    start = _value(starting, column)
    end = _value(ending, column)
    value_change = end - start
    return Delta(
        start=start,
        end=end,
        value_change=value_change,
        invested_change=_value(ending, "net_invested")
        - _value(starting, "net_invested"),
        pnl_change=_value(ending, "pnl") - _value(starting, "pnl"),
        pct=value_change / abs(start) if start else None,
    )


def window(
    series: pd.DataFrame, *, interval: Interval, as_of: date | str
) -> pd.DataFrame:
    """Return the rows of ``series`` inside the interval, both anchors included.

    The clip uses the anchors of :func:`interval_delta`, so a chart drawn from
    this frame opens on the very value its card measures from. ``ALL`` keeps
    every row up to ``as_of``. An empty series, or an ``as_of`` before every
    row, gives an empty frame of its own — never the caller's object.
    """
    frame = _prepared(series)
    anchors = _anchors(frame, interval=interval, as_of=as_of)
    if anchors is None:
        return frame.iloc[0:0].copy()

    days = frame["date"]
    inside = (days >= days.iloc[anchors[0]]) & (days <= days.iloc[anchors[1]])
    return frame[inside].reset_index(drop=True)


def _clamped(year: int, month: int, day: int) -> date:
    """The day in ``year``/``month``, pulled back to the month's last day."""
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def _anchors(
    frame: pd.DataFrame, *, interval: Interval, as_of: date | str
) -> tuple[int, int] | None:
    """Positions of the start and end rows, or ``None`` when there are none."""
    end_day = pd.Timestamp(as_of).normalize()
    reached = frame.index[frame["date"] <= end_day]
    if len(reached) == 0:
        return None
    end = int(reached[-1])

    anchor = ref_date(end_day.date(), interval)
    if anchor is None:
        return 0, end
    earlier = frame.index[
        (frame["date"] <= pd.Timestamp(anchor))
        & (frame["date"] < frame["date"].iloc[end])
    ]
    return (int(earlier[-1]) if len(earlier) else 0), end


def _prepared(series: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
    """Validate the input contract and return a sorted, day-normalised copy.

    A frame carrying more than one ``key`` is rejected rather than measured: a
    ``by="asset_class"`` series has several rows per day, and the anchors would
    silently pick whichever class happened to sort last.
    """
    if "date" not in series.columns:
        raise ValueError("series needs a 'date' column")
    if column is not None and column not in series.columns:
        raise ValueError(f"series has no column {column!r}")
    if "key" in series.columns and int(series["key"].nunique()) > 1:
        raise ValueError("interval_delta measures one series; filter by key first")

    frame = series.copy()
    days = pd.to_datetime(frame["date"])
    if isinstance(days.dtype, pd.DatetimeTZDtype):
        raise ValueError("date column must be timezone-naive")
    frame["date"] = days.dt.normalize()
    return frame.sort_values("date", kind="stable").reset_index(drop=True)


def _value(row: pd.Series, column: str) -> float:
    if column not in row.index:
        return 0.0
    value = row[column]
    return 0.0 if pd.isna(value) else float(value)
