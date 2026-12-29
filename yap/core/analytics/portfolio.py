"""What is held: the totals, the positions and how they are spread."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd

from yap.core import read_api
from yap.core.analytics.common import (
    BadArgument,
    Scope,
    asset_names,
    changes,
    daily_by_asset,
    money,
    outdated_values,
    ratio,
    text,
    unit_price,
)

SORT_KEYS = ("value", "pnl", "pnl_pct", "weight")


def _figures(row: Any) -> dict[str, Any]:
    return {
        "value": money(row["value"]),
        "net_invested": money(row["net_invested"]),
        "income_total": money(row["income_cum"]),
        "profit_total": money(row["pnl"]),
        "value_change": money(row["value_change"]),
        "invested_change": money(row["net_invested_change"]),
        "income_in_period": money(row["income_cum_change"]),
        "profit_in_period": money(row["pnl_change"]),
    }


def overview(conn: sqlite3.Connection, of: Scope) -> dict[str, Any]:
    """Totals at ``of.until`` and what changed over the period, by class."""
    series = daily_by_asset(conn, of)
    if series.empty:
        return {
            **of.header,
            **outdated_values(conn, of),
            "total": None,
            "by_asset_class": [],
        }
    per_asset = changes(series, of)
    classes = asset_names(conn)["asset_class"].reindex(per_asset.index)
    grouped = per_asset.groupby(classes).sum()
    return {
        **of.header,
        **outdated_values(conn, of),
        "total": _figures(per_asset.sum()),
        "by_asset_class": [
            {"asset_class": str(name), **_figures(row)}
            for name, row in grouped.iterrows()
        ],
    }


def _held(conn: sqlite3.Connection, of: Scope) -> pd.DataFrame:
    frame = read_api.positions(
        conn,
        as_of=of.until.isoformat(),
        display_ccy=of.currency,
        asset_class=of.asset_class,
    )
    if frame.empty:
        return frame
    return frame[(frame["value"].abs() > 0.005) | (frame["quantity"].abs() > 1e-9)]


def positions(
    conn: sqlite3.Connection,
    of: Scope,
    *,
    sort_by: str = "value",
    limit: int = 50,
    include_closed: bool = False,
) -> dict[str, Any]:
    """The holdings at ``of.until``, largest first by ``sort_by``."""
    if sort_by not in SORT_KEYS:
        raise BadArgument(f"sort_by must be one of: {', '.join(SORT_KEYS)}")
    if include_closed:
        frame = read_api.positions(
            conn,
            as_of=of.until.isoformat(),
            display_ccy=of.currency,
            asset_class=of.asset_class,
        )
    else:
        frame = _held(conn, of)
    matched = len(frame)
    if matched:
        frame = frame.sort_values(sort_by, ascending=False, na_position="last")
        frame = frame.head(max(1, min(limit, 200)))
    return {
        **of.header,
        **outdated_values(conn, of),
        "matched": matched,
        "positions": [
            {
                "identifier": text(row["identifier"]),
                "name": text(row["name"]),
                "asset_class": row["asset_class"],
                "quantity": round(float(row["quantity"]), 8),
                "price": unit_price(row["price_native"]),
                "price_currency": text(row["price_currency"]),
                "price_date": row["price_date"],
                "value": money(row["value"]),
                "net_invested": money(row["net_invested"]),
                "income": money(row["income"]),
                "profit": money(row["pnl"]),
                "profit_pct": ratio(row["pnl_pct"]),
                "weight": ratio(row["weight"]),
            }
            for _, row in frame.iterrows()
        ],
    }


def allocation(conn: sqlite3.Connection, of: Scope) -> dict[str, Any]:
    """Shares of the value by class, currency and asset, and how concentrated."""
    frame = _held(conn, of)
    total = 0.0 if frame.empty else float(frame["value"].sum())
    if total <= 0:
        return {
            **of.header,
            **outdated_values(conn, of),
            "total_value": money(total),
            "by_asset_class": [],
        }
    frame = frame.assign(share=frame["value"] / total).sort_values(
        "share", ascending=False
    )
    currencies = asset_names(conn)["currency"].reindex(frame["asset_id"])

    def split(keys: Any, label: str) -> list[dict[str, Any]]:
        sums = frame["value"].groupby(keys).sum().sort_values(ascending=False)
        return [
            {label: text(name), "value": money(value), "share": ratio(value / total)}
            for name, value in sums.items()
        ]

    hhi = float((frame["share"] ** 2).sum())
    return {
        **of.header,
        **outdated_values(conn, of),
        "total_value": money(total),
        "by_asset_class": split(frame["asset_class"].to_numpy(), "asset_class"),
        "by_asset_currency": split(currencies.to_numpy(), "currency"),
        "largest_positions": [
            {"identifier": text(row["identifier"]), "share": ratio(row["share"])}
            for _, row in frame.head(10).iterrows()
        ],
        "top_5_share": ratio(frame["share"].head(5).sum()),
        "position_count": len(frame),
        "herfindahl_index": ratio(hhi),
        "effective_positions": round(1.0 / hhi, 1),
        "note": (
            "asset currency is the one the asset is recorded in; a fund or ETF "
            "may hold other currencies inside"
        ),
    }
