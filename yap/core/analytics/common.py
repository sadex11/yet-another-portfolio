"""What every answer shares: the period, the currency and the daily series."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from yap.core import read_api
from yap.core.models import AssetClass, PriceSource, TxType

#: Longest stored text handed to a model.
MAX_TEXT = 120
_MONEY = ("value", "net_invested", "income_cum", "pnl")
#: Less than this is nothing: sold quantities leave float crumbs behind.
_NOTHING = 0.005
#: What changes how much of a holding there is.
_MOVES_HOLDING = (TxType.BUY, TxType.SELL, TxType.PRINCIPAL_REPAYMENT)


class BadArgument(ValueError):
    """A wrong argument. Its message is written for the caller to read."""


def text(value: Any, limit: int = MAX_TEXT) -> str | None:
    """Stored text on one short line.

    Names come from statements and providers. Removing line breaks and control
    characters and cutting the length leaves less room for text that poses as
    instructions to a model; it cannot remove the risk.
    """
    if value is None or pd.isna(value):
        return None
    printable = "".join(c if c.isprintable() else " " for c in str(value))
    line = " ".join(printable.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def money(value: Any) -> float | None:
    """``value`` to the cent; ``None`` when there is no number."""
    return None if value is None or pd.isna(value) else round(float(value), 2) + 0.0


def unit_price(value: Any) -> float | None:
    """A price to ten significant digits: some cost a fraction of a cent."""
    return None if value is None or pd.isna(value) else float(f"{float(value):.10g}")


def ratio(value: Any) -> float | None:
    """A fraction (0.05 is five percent) to four places."""
    return None if value is None or pd.isna(value) else round(float(value), 4) + 0.0


def parse_day(value: str | None, name: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise BadArgument(f"{name} must be a date as YYYY-MM-DD") from None


@dataclass(frozen=True)
class Scope:
    """The question's limits. ``since`` is ``None`` for the whole history."""

    currency: str
    since: date | None
    until: date
    asset_class: AssetClass | None

    @property
    def header(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "from": None if self.since is None else self.since.isoformat(),
            "to": self.until.isoformat(),
            "asset_class": None if self.asset_class is None else self.asset_class.value,
        }


def scope(
    conn: sqlite3.Connection,
    *,
    currency: str,
    from_date: str | None = None,
    to_date: str | None = None,
    asset_class: str | None = None,
    today: date | None = None,
) -> Scope:
    """Check the arguments and fill in the defaults.

    ``to_date`` defaults to the newest stored price, as the dashboard does: the
    days after it only repeat it. A transaction booked later than that, or a
    later ``from_date``, moves the end on so neither is left out.
    """
    today = today or date.today()
    since = parse_day(from_date, "from_date")
    until = parse_day(to_date, "to_date")
    if until is None:
        until = _newest_day(conn, today)
        if since is not None and until < since <= today:
            until = today
    until = min(until, today)
    if since is not None and since > until:
        raise BadArgument(f"from_date {since} is after to_date {until}")
    code = currency.strip().upper()
    if len(code) != 3 or not code.isalpha():
        raise BadArgument("currency must be a three letter code such as EUR")
    try:
        klass = None if asset_class is None else AssetClass(asset_class.lower())
    except ValueError:
        choices = ", ".join(item.value for item in AssetClass)
        raise BadArgument(f"asset_class must be one of: {choices}") from None
    return Scope(code, since, until, klass)


def _newest_day(conn: sqlite3.Connection, today: date) -> date:
    """The last day up to ``today`` with a price or a transaction."""
    newest = read_api.newest_close(conn)
    if newest is None:
        return today
    booked = read_api.transactions(conn, until=today.isoformat())["date"]
    latest = date.fromisoformat(newest)
    if not booked.empty:
        latest = max(latest, pd.Timestamp(booked.max()).date())
    return min(today, latest)


def daily_by_asset(conn: sqlite3.Connection, of: Scope) -> pd.DataFrame:
    """The daily series of every asset, from the day before the period starts.

    A period that starts at or before the first transaction is the whole
    history: there is nothing before it to measure from.
    """
    series = read_api.value_series(
        conn,
        display_ccy=of.currency,
        asset_class=of.asset_class,
        to=of.until.isoformat(),
        by="asset",
    )
    if series.empty or of.since is None:
        return series
    if of.since <= series["date"].min().date():
        return series
    base = pd.Timestamp(of.since - timedelta(days=1))
    return series[series["date"] >= base].reset_index(drop=True)


def has_base(series: pd.DataFrame, of: Scope) -> bool:
    """Whether the first day of ``series`` lies before the period."""
    return (
        not series.empty
        and of.since is not None
        and series["date"].min() < pd.Timestamp(of.since)
    )


def total(series: pd.DataFrame) -> pd.DataFrame:
    """The per-asset series added up into one line."""
    frame = series.groupby("date", as_index=False)[list(_MONEY)].sum()
    frame["key"] = "total"
    return frame


def changes(series: pd.DataFrame, of: Scope) -> pd.DataFrame:
    """End values and what moved over the period, one row per asset id."""
    ordered = series.sort_values("date", kind="stable")
    end = ordered.groupby("key")[list(_MONEY)].last()
    start = ordered.groupby("key")[list(_MONEY)].first()
    if not has_base(series, of):
        start = start * 0.0
    moved = end - start
    return end.join(moved, rsuffix="_change")


def held(series: pd.DataFrame, of: Scope) -> pd.DataFrame:
    """``series`` without the assets that had no part in the period.

    One sold before it still has rows: its cumulative figures carry on.
    """
    if series.empty:
        return series
    ordered = series.sort_values("date", kind="stable")
    grouped = ordered.groupby("key")[list(_MONEY)]
    first = grouped.first()
    inside = ordered
    if of.since is not None and has_base(series, of):
        # The day before the period only shows where it started from.
        inside = ordered[ordered["date"] >= pd.Timestamp(of.since)]
    else:
        # As in changes(): the whole history counts from nothing.
        first = first * 0.0
    active = inside["value"].abs().gt(_NOTHING).groupby(inside["key"]).any()
    changed = (grouped.last() - first).abs().gt(_NOTHING).any(axis=1)
    keys = active[active].index.union(changed[changed].index)
    return series[series["key"].isin(keys)]


def outdated_values(conn: sqlite3.Connection, of: Scope) -> dict[str, Any]:
    """A warning for holdings bought or sold since their value was last entered.

    A snapshot is the value of the whole holding, so it cannot follow a trade:
    value and profit are wrong until a newer one is entered.
    """
    book = read_api.load_ledger(conn, of.asset_class)
    until = pd.Timestamp(of.until)

    def newest(frame: pd.DataFrame) -> pd.Series:
        """The last day up to ``until`` per asset id."""
        days = pd.to_datetime(frame["date"])
        return days[days <= until].groupby(frame["asset_id"]).max()

    trades = book.transactions
    traded = newest(trades[trades["type"].astype(str).isin(_MOVES_HOLDING)])
    # An asset with no snapshot at all is carried at cost, which follows trades.
    entered = newest(book.prices)
    snapshots = book.assets[book.assets["price_source"] == PriceSource.SNAPSHOT.value]
    names = [
        str(text(identifier))
        for key, identifier in zip(snapshots["id"], snapshots["identifier"])
        if key in traded.index and key in entered.index and traded[key] > entered[key]
    ]
    if not names:
        return {}
    return {
        "outdated_values": sorted(names),
        "warning": (
            "these were bought or sold after their value was last entered, so "
            "their value and profit, and any total with them, are wrong until a "
            "newer value is entered"
        ),
    }


def asset_names(conn: sqlite3.Connection) -> pd.DataFrame:
    """``identifier``, ``name``, ``asset_class``, ``currency`` by asset id."""
    return read_api.assets(conn).set_index("id")[
        ["identifier", "name", "asset_class", "currency", "price_source"]
    ]
