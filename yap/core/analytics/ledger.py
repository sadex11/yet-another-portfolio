"""Income and the transactions themselves."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd

from yap.core import read_api
from yap.core.analytics.common import (
    BadArgument,
    Scope,
    asset_names,
    money,
    text,
    unit_price,
)
from yap.core.metrics import income as income_metrics
from yap.core.metrics.fx_matrix import convert_at_date, daily_grid, to_display_matrix
from yap.core.models import TxType

GROUPS = ("total", "asset_class", "asset")
PERIODS = {"month": "M", "quarter": "Q", "year": "Y"}
MAX_ROWS = 500


def _day(value: object) -> str:
    return pd.Timestamp(str(value)).strftime("%Y-%m-%d")


def income(
    conn: sqlite3.Connection, of: Scope, *, period: str = "month", group_by: str
) -> dict[str, Any]:
    """Dividends and interest per period, converted at the day each was paid."""
    if period not in PERIODS:
        raise BadArgument(f"period must be one of: {', '.join(PERIODS)}")
    if group_by not in GROUPS:
        raise BadArgument(f"group_by must be one of: {', '.join(GROUPS)}")
    ledger = read_api.load_ledger(conn, of.asset_class)
    frame = ledger.transactions
    if not frame.empty:
        days = pd.to_datetime(frame["date"])
        keep = frame["type"].astype(str).isin(income_metrics.INCOME_VALUES)
        keep &= days <= pd.Timestamp(of.until)
        if of.since is not None:
            keep &= days >= pd.Timestamp(of.since)
        frame = frame[keep]
    if frame.empty:
        return {**of.header, "total_income": 0.0, "rows": []}
    days = pd.to_datetime(frame["date"])
    converted = convert_at_date(
        frame,
        to_display_matrix(ledger.fx, daily_grid(days.min(), days.max()), of.currency),
    )
    by = {"total": None, "asset_class": "asset_class", "asset": "asset_id"}[group_by]
    grouped = income_metrics.income_frame(converted, freq=PERIODS[period], by=by)
    names = asset_names(conn) if group_by == "asset" else None

    def labels(key: str) -> dict[str, str | None]:
        if names is None:
            return {"key": text(key)}
        # Grouped by id: two assets may share a ticker.
        asset = names.loc[int(float(key))]
        return {
            "key": text(asset["identifier"]),
            "name": text(asset["name"]),
            "asset_class": str(asset["asset_class"]),
        }

    rows = [
        {
            "period_start": _day(row["date"]),
            **labels(row["key"]),
            "income": money(row["income"]),
        }
        for _, row in grouped.iterrows()
    ]
    # Grouped by asset id, but read, and cut, by ticker.
    rows.sort(
        key=lambda row: (
            row["period_start"],
            row["key"] or "",
            row.get("asset_class") or "",
        )
    )
    return {
        **of.header,
        "period": period,
        "total_income": money(converted["amount_display"].sum()),
        "matched": len(grouped),
        "rows": rows[-MAX_ROWS:],
    }


def transactions(
    conn: sqlite3.Connection,
    of: Scope,
    *,
    types: list[str] | None = None,
    identifier: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Recorded transactions, newest first, in the currency they happened in."""
    try:
        wanted = None if types is None else [TxType(item.upper()) for item in types]
    except ValueError:
        choices = ", ".join(item.value for item in TxType)
        raise BadArgument(f"types must be among: {choices}") from None
    frame = read_api.transactions(
        conn,
        asset_class=of.asset_class,
        types=wanted,
        since=None if of.since is None else of.since.isoformat(),
        until=of.until.isoformat(),
    )
    if identifier is not None:
        # As the other tools show it, which is not always as it is stored.
        wanted_name = (text(identifier) or "").casefold()
        shown_as = frame["identifier"].map(lambda v: (text(v) or "").casefold())
        frame = frame[shown_as == wanted_name]
    totals = (
        []
        if frame.empty
        else [
            {
                "type": str(kind),
                "currency": text(currency),
                "count": len(rows),
                "amount": money(rows["amount"].sum()),
            }
            for (kind, currency), rows in frame.groupby(["type", "currency"])
        ]
    )
    shown = frame.iloc[::-1].head(max(1, min(limit, MAX_ROWS)))
    return {
        "from": of.header["from"],
        "to": of.header["to"],
        "asset_class": of.header["asset_class"],
        "matched": len(frame),
        "totals": totals,
        "transactions": [
            {
                "date": _day(row["date"]),
                "type": row["type"],
                "identifier": text(row["identifier"]),
                "asset_class": row["asset_class"],
                "quantity": (
                    None if pd.isna(row["quantity"]) else float(row["quantity"])
                ),
                "price": unit_price(row["price"]),
                "amount": money(row["amount"]),
                "currency": text(row["currency"]),
                "source": text(row["source"]),
            }
            for _, row in shown.iterrows()
        ],
        "note": (
            "as recorded, not adjusted for splits; negative amounts are money "
            "paid out"
        ),
    }
