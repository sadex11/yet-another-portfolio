"""How current and how complete the data is."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any

import pandas as pd

from yap.core import read_api
from yap.core.analytics.common import text
from yap.core.models import PriceSource, TxType
from yap.core.repositories import prices as prices_repo


def data_status(conn: sqlite3.Connection, today: date) -> dict[str, Any]:
    """What a reader should know before trusting any figure.

    Sync error texts are left out: they can quote paths and provider answers.
    """
    assets = read_api.assets(conn)
    transactions = read_api.transactions(conn)
    stale = read_api.staleness(conn, today)
    prices = prices_repo.fetch(conn)
    last_close = (
        {} if prices.empty else prices.groupby("asset_id")["date"].max().to_dict()
    )

    def valued_by(source: PriceSource) -> list[dict[str, Any]]:
        rows = assets[assets["price_source"] == source.value]
        return [
            {
                "identifier": text(row["identifier"]),
                "asset_class": row["asset_class"],
                "last_price_date": _day(last_close.get(row["id"])),
            }
            for _, row in rows.iterrows()
        ]

    dates = [_day(value) for value in transactions["date"]]
    unknown = (
        0
        if transactions.empty
        else int((transactions["type"] == TxType.UNKNOWN.value).sum())
    )
    return {
        "today": today.isoformat(),
        "newest_price_date": read_api.newest_close(conn),
        "stale": None if stale is None else stale.reason,
        "assets_by_class": {
            str(name): int(count)
            for name, count in assets["asset_class"].value_counts().items()
        },
        "transaction_count": len(transactions),
        "first_transaction_date": min(filter(None, dates), default=None),
        "last_transaction_date": max(filter(None, dates), default=None),
        "unrecognised_transaction_count": unknown,
        "valued_by_snapshot": valued_by(PriceSource.SNAPSHOT),
        "without_price_source": valued_by(PriceSource.NONE),
        "sync_jobs": [
            {
                "job": text(row["job"]),
                "last_status": row["status"],
                "last_success_at": _text(row["last_success_at"]),
            }
            for _, row in read_api.last_sync(conn).iterrows()
        ],
    }


def _text(value: Any) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def _day(value: Any) -> str | None:
    text = _text(value)
    return None if text is None else text[:10]
