"""Historical FX, applied when the data is read rather than when it is written.

Everything is stored against EUR, so converting ``c -> display`` on a day is
``rate(display) / rate(c)``. The result is one wide matrix (days × currencies)
that every other metric multiplies into. A rate that is not there raises
:class:`MissingFx`: a silent zero would look like a real loss.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

# Read from ``models``, which every layer may import: metrics take frames, never
# a connection, so this layer must not reach into the repositories package for
# it -- but the base currency is domain vocabulary, not a storage detail, and
# one definition is what keeps the matrix and the table agreeing.
from yap.core.models import BASE_CURRENCY

__all__ = [
    "BASE_CURRENCY",
    "MissingFx",
    "convert_at_date",
    "daily_grid",
    "ffill_onto",
    "to_display_matrix",
]


class MissingFx(Exception):
    """No exchange rate for one or more currencies on the dates needed."""

    def __init__(self, missing: list[tuple[str, str]]) -> None:
        self.missing = missing
        detail = ", ".join(f"{currency} from {day}" for currency, day in missing)
        super().__init__(f"No exchange rate for {detail}")


def daily_grid(start: str | date, end: str | date) -> pd.DatetimeIndex:
    """Return every calendar day from ``start`` to ``end``, inclusive."""
    first = pd.Timestamp(start).normalize()
    last = pd.Timestamp(end).normalize()
    if first > last:
        raise ValueError(f"end {last.date()} is before start {first.date()}")
    return pd.date_range(start=first, end=last, freq="D", name="date")


def ffill_onto(frame: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Return ``frame`` on ``grid``, carrying each column forward but not back.

    Rates and closes are both recorded on the days somebody published one, so
    both have to be spread over the weekends, holidays and quiet weeks in
    between. Days before a column's first value stay ``NaN``: carrying a value
    backwards would invent a rate, or a price, that nobody quoted.
    """
    return frame.reindex(frame.index.union(grid)).sort_index().ffill().loc[grid]


def to_display_matrix(
    fx: pd.DataFrame, grid: pd.DatetimeIndex, display_ccy: str
) -> pd.DataFrame:
    """Return per-day multipliers turning each currency into ``display_ccy``.

    ``fx`` is the frame ``repositories.fx.fetch`` produces (``date, base,
    quote, rate, source``), every row quoting one unit of ``EUR``. Quotes are
    carried forward over the days that have no rate of their own — weekends and
    holidays — but never backwards, so a day before a currency's first rate
    stays ``NaN`` and any value converted on it raises rather than reading zero.

    Raises:
        MissingFx: ``display_ccy`` has no rate at all.
        ValueError: a row is quoted against something other than ``EUR``.
    """
    rates = pd.DataFrame({BASE_CURRENCY: 1.0}, index=grid)

    if not fx.empty:
        _check_base(fx)
        wide = (
            # ``repositories.fx`` keys rows on (date, base, quote), so a day
            # quotes a currency once; ``last`` only settles a hand-built frame,
            # and settles it on input row order.
            fx.assign(date=pd.to_datetime(fx["date"]).dt.normalize())
            .pivot_table(index="date", columns="quote", values="rate", aggfunc="last")
            .drop(columns=BASE_CURRENCY, errors="ignore")
        )
        rates = rates.join(ffill_onto(wide, grid))

    if display_ccy not in rates.columns:
        first = grid[0].strftime("%Y-%m-%d") if len(grid) else ""
        raise MissingFx([(display_ccy, first)])

    return rates.rdiv(rates[display_ccy], axis=0)


def convert_at_date(
    frame: pd.DataFrame,
    matrix: pd.DataFrame,
    *,
    value_col: str = "amount",
    date_col: str = "date",
    currency_col: str = "currency",
    out_col: str = "amount_display",
) -> pd.DataFrame:
    """Return a copy of ``frame`` with ``out_col`` in the display currency.

    Every row is multiplied by the factor its own day and currency name from
    :func:`to_display_matrix`, so a frame spanning years is converted at the
    rate of each row's date rather than at today's.

    A ``NaN`` value converts to ``NaN`` rather than to 0.0 — an amount nobody
    recorded is not an amount of zero.

    Raises:
        KeyError: ``frame`` has no ``date_col``, ``currency_col`` or
            ``value_col`` — checked even when the frame is empty.
        ValueError: the date column is timezone-aware or holds a null date.
        MissingFx: a row's currency is outside the matrix, or its day has no
            rate yet — reported once per currency with the first day it fails.
    """
    for column in (date_col, currency_col, value_col):
        if column not in frame.columns:
            raise KeyError(f"frame has no column {column!r}")

    converted = frame.copy()
    if frame.empty:
        converted[out_col] = pd.Series(dtype="float64")
        return converted

    long = (
        matrix.melt(ignore_index=False, var_name="_ccy", value_name="_factor")
        .rename_axis("_day")
        .reset_index()
    )
    keyed = pd.DataFrame(
        {
            "_day": _days(frame[date_col]),
            "_ccy": frame[currency_col].astype(str),
        }
    )
    merged = keyed.merge(long, on=["_day", "_ccy"], how="left")

    missing = merged[merged["_factor"].isna()]
    if not missing.empty:
        first = missing.groupby("_ccy")["_day"].min().sort_index()
        raise MissingFx(
            [(str(ccy), day.strftime("%Y-%m-%d")) for ccy, day in first.items()]
        )

    converted[out_col] = merged["_factor"].to_numpy() * pd.to_numeric(
        frame[value_col]
    ).to_numpy(dtype="float64")
    return converted


def _check_base(fx: pd.DataFrame) -> None:
    """Reject rates quoted against anything but ``EUR``.

    The whole matrix is built by dividing one EUR quote by another, so a row on
    a different base would not be converted — it would be read as if it were an
    EUR quote and silently move every amount in that currency.
    """
    if "base" not in fx.columns:
        return
    foreign = sorted({str(base) for base in fx["base"].unique()} - {BASE_CURRENCY})
    if foreign:
        raise ValueError(
            f"fx frame must be quoted against {BASE_CURRENCY}; found bases: {foreign}"
        )


def _days(column: pd.Series) -> pd.Series:
    """Return ``column`` as timezone-naive days, rejecting what cannot be one."""
    days = pd.to_datetime(column)
    if isinstance(days.dtype, pd.DatetimeTZDtype):
        raise ValueError("date column must be timezone-naive")
    if days.isna().any():
        raise ValueError("date column holds a null date")
    return days.dt.normalize()
