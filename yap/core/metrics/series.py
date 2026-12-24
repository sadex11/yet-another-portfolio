"""Daily portfolio series, built with pivots and cumulative sums.

The old code walked days × purchases in Python. Here every transaction lands
in a wide frame indexed by the day grid, so cost basis, prices and value are
three vectorised steps and the P/L identity holds by construction:
``pnl = value - net_invested + income_cum``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yap.core.metrics.fx_matrix import (
    MissingFx,
    convert_at_date,
    ffill_onto,
    to_display_matrix,
)
from yap.core.models import (
    INCOME_TYPES,
    INVESTED_TYPES,
    PriceSource,
    TxType,
)

#: What a keyed series is labelled with: an asset class name, or an asset id.
SeriesKey = str | int

_QUANTITY_TYPES: tuple[str, ...] = (TxType.BUY.value, TxType.SELL.value)
_INVESTED_VALUES: tuple[str, ...] = tuple(sorted(item.value for item in INVESTED_TYPES))
_INCOME_VALUES: tuple[str, ...] = tuple(sorted(item.value for item in INCOME_TYPES))


@dataclass(frozen=True, slots=True)
class CostBasis:
    """Cumulative quantity, net invested and income, per asset per day."""

    quantity: pd.DataFrame
    invested: pd.DataFrame
    income: pd.DataFrame


def cost_basis_series(
    tx: pd.DataFrame, grid: pd.DatetimeIndex, *, amount_col: str = "amount_display"
) -> CostBasis:
    """Accumulate the ledger onto ``grid``.

    ``tx`` needs ``asset_id``, ``date``, ``type``, ``quantity`` and
    ``amount_col`` (already in the display currency). A transaction from before
    ``grid[0]`` is an opening balance: it is clipped onto the first day, so a
    window that starts mid-history still carries the position it opened.
    Transactions after ``grid[-1]`` have not happened yet as far as the window
    is concerned, and are dropped.

    ``UNKNOWN`` rows land in none of the three totals: the type says nobody
    knows what the money did, and guessing would move the P/L.
    """
    empty = pd.DataFrame(index=grid, dtype="float64")
    if tx.empty or grid.empty:
        return CostBasis(empty.copy(), empty.copy(), empty.copy())

    dates = pd.to_datetime(tx["date"]).dt.normalize()
    types = tx["type"].astype(str)
    amount = pd.to_numeric(tx[amount_col]).astype("float64").fillna(0.0)
    quantity = pd.to_numeric(tx["quantity"]).astype("float64").fillna(0.0)
    work = pd.DataFrame(
        {
            "date": dates.where(dates >= grid[0], grid[0]),
            "asset_id": pd.to_numeric(tx["asset_id"]).astype("int64"),
            # A BUY is stored negative, so ``net_invested`` is the sign flip of
            # the cash flow; income keeps the sign it was recorded with.
            "qty_delta": quantity.where(types.isin(_QUANTITY_TYPES), 0.0),
            "invested_delta": (-amount).where(types.isin(_INVESTED_VALUES), 0.0),
            "income_delta": amount.where(types.isin(_INCOME_VALUES), 0.0),
        }
    ).loc[dates <= grid[-1]]

    if work.empty:
        return CostBasis(empty.copy(), empty.copy(), empty.copy())

    return CostBasis(
        quantity=_cumulative(work, "qty_delta", grid),
        invested=_cumulative(work, "invested_delta", grid),
        income=_cumulative(work, "income_delta", grid),
    )


def price_matrix(
    prices: pd.DataFrame, fx: pd.DataFrame, grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """Return each asset's daily close on ``grid``, in the display currency.

    Closes are carried forward over the days that have none of their own —
    weekends, holidays, a fund that only prices weekly — but never backwards:
    a day before an asset's first close stays ``NaN`` so :func:`value_matrix`
    can fall back to what the holding cost.

    A day that *does* have a close but no rate to convert it with is the other
    case entirely, and raises: a missing rate must never quietly turn a priced
    holding into its cost basis.

    Raises:
        MissingFx: an asset is quoted in a currency the matrix has no column
            for, or has a close on a day whose rate for that currency is
            missing — reported once per currency with the first day it fails.
    """
    if prices.empty:
        return pd.DataFrame(index=grid, dtype="float64")

    frame = prices.assign(
        date=pd.to_datetime(prices["date"]).dt.normalize(),
        close=pd.to_numeric(prices["close"]).astype("float64"),
    )
    wide = frame.pivot_table(
        index="date", columns="asset_id", values="close", aggfunc="last"
    ).sort_index()
    aligned = ffill_onto(wide, grid)

    currency = frame.groupby("asset_id")["currency"].last().astype(str)
    unknown = sorted(set(currency.unique()) - set(fx.columns))
    if unknown:
        first = grid[0].strftime("%Y-%m-%d") if len(grid) else ""
        raise MissingFx([(item, first) for item in unknown])

    # One factor column per asset, in the asset order of ``aligned``, so the
    # whole matrix converts in a single multiply.
    factors = fx.reindex(index=grid, columns=currency.reindex(aligned.columns))
    factors.columns = aligned.columns
    converted = aligned.mul(factors)

    unconvertible = aligned.notna() & converted.isna()
    if bool(unconvertible.to_numpy().any()):
        raise _missing_fx(unconvertible, currency)
    return converted


def value_matrix(
    cost: CostBasis, price: pd.DataFrame, *, snapshot_assets: Collection[int]
) -> pd.DataFrame:
    """Return each asset's daily market value in the display currency.

    A snapshot asset's stored close is already a total value; a priced asset is
    ``quantity × close``; anything without a close falls back to what is still
    in it, so a brand-new holding is never worth zero.

    That fallback is floored at zero. Cost basis can go negative — a bond
    bought for 25 000 and repaid 30 000, a P2P position whose principal came
    back beyond the window — and a negative *value* is not a thing anyone can
    hold: it would make the portfolio total too small, give the asset a
    negative weight, and hide the realised gain that put it there. Flooring
    leaves ``value = 0`` and ``pnl = value - net_invested + income_cum`` equal
    to the realised profit, which is exactly right, and keeps weights summing
    to one.

    Only assets the ledger knows about are valued. A price series for something
    nobody ever bought is not a holding, and would otherwise show up as a
    column of ``NaN`` — and, once keyed, as a phantom series.
    """
    grid = cost.invested.index
    columns = pd.Index(sorted(cost.invested.columns))
    invested = _aligned(cost.invested, grid, columns)
    quantity = _aligned(cost.quantity, grid, columns)
    close = _aligned(price, grid, columns)

    is_snapshot = columns.isin(set(snapshot_assets)).reshape(1, -1)
    candidate = np.where(is_snapshot, close, quantity * close)
    return pd.DataFrame(
        np.where(np.isnan(candidate), np.maximum(invested, 0.0), candidate),
        index=grid,
        columns=columns,
    )


def snapshot_ids(assets: pd.DataFrame) -> set[int]:
    """Return the ids of the assets whose stored close is already a total value."""
    if assets.empty:
        return set()
    flagged = assets.loc[
        assets["price_source"].astype(str) == PriceSource.SNAPSHOT.value, "id"
    ]
    return set(pd.to_numeric(flagged).astype("int64").tolist())


def snapshot_keys(
    columns: pd.Index,
    keys: Mapping[int, SeriesKey] | None,
    snapshot_asset_ids: Collection[int],
) -> set[SeriesKey]:
    """Every key that folds in at least one snapshot-priced asset.

    Detection is per-asset (:func:`snapshot_ids`, keyed off each asset's own
    ``price_source``), never per-``kind`` -- a hand-typed kind string is not a
    reliable signal of whether an asset's close is a total value or a
    per-unit price.
    """
    tainted_columns = [column for column in columns if column in snapshot_asset_ids]
    if not tainted_columns:
        return set()
    if keys is None:
        return {"total"}
    return {keys.get(column, "unknown") for column in tainted_columns}


def valuation_frames(
    assets: pd.DataFrame,
    tx: pd.DataFrame,
    prices: pd.DataFrame,
    fx: pd.DataFrame,
    *,
    grid: pd.DatetimeIndex,
    display_ccy: str,
) -> tuple[CostBasis, pd.DataFrame]:
    """Return the cost basis and the value matrix for one window, in one call.

    This is the whole valuation pipeline — display matrix, converted ledger,
    cost basis, prices, value — and it is shared so that a position row and the
    last day of a chart cannot drift apart. ``tx`` and ``prices`` are whatever
    the caller has already narrowed to (a class, an asset, a window); ``fx`` is
    the raw rate frame.

    Only the closes of assets the cost basis actually holds are priced: a close
    for something nobody owns cannot change a value, but its currency could
    abort the whole window with :class:`MissingFx`.

    Raises:
        MissingFx: a transaction, or a held asset's close, has no rate on its
            day.
    """
    matrix = to_display_matrix(fx, grid, display_ccy)
    cost = cost_basis_series(convert_at_date(tx, matrix), grid)
    held = prices[prices["asset_id"].isin(cost.invested.columns)]
    value = value_matrix(
        cost, price_matrix(held, matrix, grid), snapshot_assets=snapshot_ids(assets)
    )
    return cost, value


def value_series_frame(
    value: pd.DataFrame,
    cost: CostBasis,
    *,
    keys: Mapping[int, SeriesKey] | None = None,
) -> pd.DataFrame:
    """Melt the wide frames into ``[date, key, value, net_invested, income_cum, pnl]``.

    Without ``keys`` the whole portfolio is one ``total`` series; with them the
    assets are summed per key, which is how a class page or an allocation
    breakdown gets its lines. An asset that ``keys`` does not name is summed
    into an ``"unknown"`` series rather than dropped, so the keyed lines always
    add up to the total.
    """
    parts = [
        _long(value, "value", keys),
        _long(cost.invested, "net_invested", keys),
        _long(cost.income, "income_cum", keys),
    ]
    frame = parts[0]
    for part in parts[1:]:
        frame = frame.merge(part, on=["date", "key"], how="outer")
    frame = frame.fillna(
        {"value": 0.0, "net_invested": 0.0, "income_cum": 0.0}
    ).sort_values(["date", "key"], kind="stable")
    frame["pnl"] = frame["value"] - frame["net_invested"] + frame["income_cum"]
    return frame.reset_index(drop=True)[
        ["date", "key", "value", "net_invested", "income_cum", "pnl"]
    ]


def _cumulative(
    work: pd.DataFrame, column: str, grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """Sum one delta column per day and asset, then run it along ``grid``."""
    wide = work.pivot_table(
        index="date", columns="asset_id", values=column, aggfunc="sum"
    )
    return wide.reindex(grid).astype("float64").fillna(0.0).cumsum()


def _missing_fx(unconvertible: pd.DataFrame, currency: pd.Series) -> MissingFx:
    """Name the currencies whose rate is missing, and the first day each fails."""
    flagged = (
        unconvertible.melt(ignore_index=False, var_name="asset_id", value_name="bad")
        .rename_axis("day")
        .reset_index()
    )
    flagged = flagged[flagged["bad"]]
    first = (
        flagged.assign(ccy=flagged["asset_id"].map(currency))
        .groupby("ccy")["day"]
        .min()
        .sort_index()
    )
    return MissingFx(
        [(str(ccy), day.strftime("%Y-%m-%d")) for ccy, day in first.items()]
    )


def _aligned(
    frame: pd.DataFrame, index: pd.Index, columns: pd.Index
) -> npt.NDArray[np.float64]:
    """Return ``frame`` as a float array shaped ``(len(index), len(columns))``."""
    return (
        frame.reindex(index=index, columns=columns)
        .astype("float64")
        .to_numpy(dtype="float64")
    )


def _long(
    frame: pd.DataFrame, name: str, keys: Mapping[int, SeriesKey] | None
) -> pd.DataFrame:
    grouped = _grouped(frame, keys)
    grouped.index.name = "date"
    return grouped.melt(
        ignore_index=False, var_name="key", value_name=name
    ).reset_index()


def _grouped(frame: pd.DataFrame, keys: Mapping[int, SeriesKey] | None) -> pd.DataFrame:
    if frame.shape[1] == 0:
        return pd.DataFrame({"total": 0.0}, index=frame.index, dtype="float64")
    if keys is None:
        return frame.sum(axis=1).to_frame("total")
    renamed = frame.rename(columns=lambda column: keys.get(column, "unknown"))
    return renamed.T.groupby(level=0).sum().T
