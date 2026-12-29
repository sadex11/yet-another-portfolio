"""How it did over a period, and which holdings did it."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd

from yap.core.analytics.common import (
    Scope,
    asset_names,
    changes,
    daily_by_asset,
    has_base,
    held,
    money,
    outdated_values,
    ratio,
    total,
    text,
)
from yap.core.metrics.returns import (
    MIN_HISTORY_DAYS,
    dietz,
    drawdown,
    monthly_returns,
    total_value,
    twr_index,
    xirr,
)
from yap.core.models import PriceSource

#: Months listed at most, newest kept.
MAX_MONTHS = 120


def performance(conn: sqlite3.Connection, of: Scope) -> dict[str, Any]:
    """Dietz, TWR, XIRR, drawdown and monthly returns for the period.

    The same calculations the dashboard runs, cut to the period: the dashboard
    takes XIRR and annualised TWR over the whole history.
    """
    series = daily_by_asset(conn, of)
    empty = {**of.header, "days": 0, "dietz_return": None, "monthly_returns": []}
    if series.empty:
        return {**empty, **outdated_values(conn, of)}
    whole = total(series)
    first, last = whole["date"].iloc[0], whole["date"].iloc[-1]
    days = int((last - first).days)
    values = total_value(whole)

    flows = whole["net_invested"].diff().iloc[1:]
    flows.index = whole["date"].iloc[1:]
    period_dietz = dietz(
        flows,
        start=first,
        end=last,
        start_value=float(values.iloc[0]),
        end_value=float(values.iloc[-1]),
    )

    # TWR chains daily returns, which a value typed in now and then cannot give.
    priced = series[~series["is_snapshot"]]
    in_period = held(series, of)
    excluded = in_period.loc[in_period["is_snapshot"], "key"].unique()
    twr = twr_annual = max_drawdown = None
    if not priced.empty:
        line = total(priced)
        active = (line[["value", "net_invested", "income_cum"]] != 0).any(axis=1)
        line = line[active.cummax()]
        if len(line) > 1:
            index = twr_index(line)
            twr = float(index.iloc[-1] / index.iloc[0] - 1.0)
            max_drawdown = drawdown(index)
            span = int((line["date"].iloc[-1] - line["date"].iloc[0]).days)
            if span >= MIN_HISTORY_DAYS and twr > -1.0:
                twr_annual = (1.0 + twr) ** (365.0 / span) - 1.0

    money_weighted = None
    if days >= MIN_HISTORY_DAYS:
        # From the investor's side: the value at the start is paid in, later
        # contributions too, and the value plus the period's income comes back.
        base = has_base(series, of)
        start = whole["value"] if base else whole["net_invested"]
        opening = float(start.iloc[0])
        earned_before = float(whole["income_cum"].iloc[0]) if base else 0.0
        cashflows = [(first, -opening)]
        paid_in = flows.to_numpy(dtype="float64")
        cashflows += zip(flows.index, (-paid_in).tolist(), strict=True)
        cashflows.append((last, float(values.iloc[-1]) - earned_before))
        money_weighted = xirr(cashflows)

    months = monthly_returns(whole)
    if of.since is not None and not months.empty:
        months = months[months["date"] >= pd.Timestamp(of.since).replace(day=1)]
    names = asset_names(conn)["identifier"]
    return {
        **of.header,
        **outdated_values(conn, of),
        "days": days,
        "dietz_return": ratio(period_dietz),
        "twr_return": ratio(twr),
        "twr_annualized": ratio(twr_annual),
        "xirr_annualized": ratio(money_weighted),
        "max_drawdown": ratio(max_drawdown),
        "monthly_returns": [
            {
                "month": row["date"].strftime("%Y-%m"),
                "return": ratio(row["return_pct"]),
            }
            for _, row in months.tail(MAX_MONTHS).iterrows()
        ],
        "excluded_from_twr_and_drawdown": sorted(
            str(text(names[key])) for key in excluded
        ),
        "note": "returns are fractions: 0.05 is five percent",
    }


def contribution(
    conn: sqlite3.Connection, of: Scope, *, limit: int = 20
) -> dict[str, Any]:
    """Profit made over the period, per asset. The parts add up to the total."""
    daily = daily_by_asset(conn, of)
    if daily.empty:
        return {**of.header, "total_profit": None, "matched": 0, "assets": []}
    series = held(daily, of)
    if series.empty:
        # There is history, but nothing was held in this period.
        return {
            **of.header,
            **outdated_values(conn, of),
            "total_profit": 0.0,
            "matched": 0,
            "assets": [],
        }
    per_asset = changes(series, of)
    profit = per_asset["pnl_change"]
    whole = float(profit.sum())
    ordered = per_asset.loc[profit.abs().sort_values(ascending=False).index]
    shown = ordered.head(max(1, min(limit, 200))).join(asset_names(conn))
    rest = ordered.iloc[len(shown) :]
    return {
        **of.header,
        **outdated_values(conn, of),
        "total_profit": money(whole),
        "matched": len(ordered),
        "assets": [
            {
                "identifier": text(row["identifier"]),
                "asset_class": row["asset_class"],
                "profit": money(row["pnl_change"]),
                "of_which_income": money(row["income_cum_change"]),
                "value_at_end": money(row["value"]),
                "valued_by_snapshot": row["price_source"] == PriceSource.SNAPSHOT.value,
            }
            for _, row in shown.iterrows()
        ],
        "other_assets_profit": money(rest["pnl_change"].sum()) if len(rest) else 0.0,
    }
