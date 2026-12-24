"""Current holdings: one row per asset, valued at a chosen day.

Everything is derived from the same wide frames the charts use, so a card and
a chart can never disagree: the position row is simply the last row of the
daily series.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from yap.core.metrics.fx_matrix import daily_grid
from yap.core.metrics.series import valuation_frames
from yap.core.models import AssetClass, Ledger

POSITION_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "asset_class",
    "identifier",
    "name",
    "quantity",
    "price_native",
    "price_currency",
    "price_date",
    "value",
    "net_invested",
    "income",
    "pnl",
    "pnl_pct",
    "weight",
)


def build_positions(
    ledger: Ledger,
    *,
    as_of: str,
    display_ccy: str,
    asset_class: AssetClass | None = None,
) -> pd.DataFrame:
    """Return the holdings table for ``as_of`` in ``display_ccy``.

    One row per asset the ledger knows — an asset nobody has bought yet, or one
    that has been sold out, is worth 0.0 rather than ``NaN``. Money columns are
    converted at each transaction's own day; ``price_native`` keeps the close in
    the currency it was quoted in, which is what the table displays next to it.
    ``price_native``, ``price_currency`` and ``price_date`` are ``object``
    columns holding ``None`` — not ``NaN`` — for an asset that has no close.

    ``pnl`` is ``value - net_invested + income``, the same identity the daily
    series holds to. ``pnl_pct`` is a *fraction* of what is still invested, and
    is ``NaN`` when nothing is: a percentage of zero — or of a cost basis a
    profitable sale pushed below zero — would be noise, not a return.
    ``weight`` is normalised over the rows returned, so filtering by class
    reweights the table rather than leaving it summing to a fraction.

    Raises:
        MissingFx: a transaction or close has no rate on its day.
    """
    assets = ledger.assets
    if asset_class is not None:
        assets = assets[assets["asset_class"] == str(asset_class)]
    if assets.empty:
        return pd.DataFrame(columns=list(POSITION_COLUMNS))

    assets = assets.reset_index(drop=True)
    asset_ids = pd.Index(pd.to_numeric(assets["id"]).astype("int64"), name="asset_id")
    day = pd.Timestamp(as_of).normalize()

    tx = _upto(ledger.transactions, asset_ids, day)
    prices = _upto(ledger.prices, asset_ids, day)
    grid = daily_grid(min(tx["date"].min(), day) if not tx.empty else day, day)
    cost, value = valuation_frames(
        assets, tx, prices, ledger.fx, grid=grid, display_ccy=display_ccy
    )

    native = _native_prices(prices, asset_ids)
    frame = pd.DataFrame(
        {
            "asset_id": asset_ids.to_numpy(),
            "asset_class": assets["asset_class"].to_numpy(),
            "identifier": assets["identifier"].to_numpy(),
            "name": assets["name"].to_numpy(),
            "quantity": _final(cost.quantity, asset_ids),
            "price_native": native["close"].to_numpy(),
            "price_currency": native["currency"].to_numpy(),
            "price_date": native["date"].to_numpy(),
            "value": _final(value, asset_ids),
            "net_invested": _final(cost.invested, asset_ids),
            "income": _final(cost.income, asset_ids),
        }
    )
    frame["pnl"] = frame["value"] - frame["net_invested"] + frame["income"]
    invested = frame["net_invested"].where(frame["net_invested"] > 0)
    frame["pnl_pct"] = frame["pnl"] / invested

    total = float(frame["value"].sum())
    frame["weight"] = frame["value"] / total if total else 0.0
    return frame[list(POSITION_COLUMNS)]


def _upto(frame: pd.DataFrame, asset_ids: pd.Index, day: pd.Timestamp) -> pd.DataFrame:
    """Return the rows of ``frame`` for these assets, up to and including ``day``."""
    selected = frame[frame["asset_id"].isin(asset_ids)].copy()
    selected["date"] = pd.to_datetime(selected["date"]).dt.normalize()
    return selected[selected["date"] <= day]


def _native_prices(prices: pd.DataFrame, asset_ids: pd.Index) -> pd.DataFrame:
    """Return each asset's last stored close, in the currency it was quoted in.

    All three columns are ``object``-typed and an asset with no close at all
    gets ``None`` in every one of them, never ``NaN``. "There is no close" is
    the absence of a price, not a numeric one: a float ``NaN`` in
    ``price_native`` would be formatted, exported and compared as a number, and
    a ``NaN`` beside a real ``price_currency`` string reads as a currency
    called "nan".
    """
    if prices.empty:
        return pd.DataFrame(
            {
                "close": _absent(asset_ids),
                "currency": _absent(asset_ids),
                "date": _absent(asset_ids),
            }
        )

    last = (
        prices.sort_values("date", kind="stable")
        .groupby("asset_id")[["close", "currency", "date"]]
        .last()
        .reindex(asset_ids)
    )
    return pd.DataFrame(
        {
            "close": _nulled(pd.to_numeric(last["close"]).astype("float64")),
            "currency": _nulled(last["currency"]),
            "date": _nulled(last["date"].dt.strftime("%Y-%m-%d")),
        }
    )


def _absent(asset_ids: pd.Index) -> pd.Series:
    """Return an all-``None`` object column, one entry per asset.

    Built from a list rather than from a scalar: pandas turns a scalar ``None``
    into ``NaN`` even under ``dtype="object"``.
    """
    return pd.Series([None] * len(asset_ids), index=asset_ids, dtype="object")


def _nulled(column: pd.Series) -> pd.Series:
    """Return ``column`` as ``object``, every missing value a real ``None``."""
    return column.astype("object").where(column.notna(), None)


def _final(frame: pd.DataFrame, asset_ids: pd.Index) -> npt.NDArray[np.float64]:
    """Return the last day of a wide series, one value per asset, 0.0 for none."""
    if frame.empty:
        return np.zeros(len(asset_ids), dtype="float64")
    return (
        frame.iloc[-1]
        .reindex(asset_ids)
        .astype("float64")
        .fillna(0.0)
        .to_numpy(dtype="float64")
    )
