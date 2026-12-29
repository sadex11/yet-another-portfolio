"""Everything the UI is allowed to know about the database.

One module, plain functions, frames in and out. The UI never touches a
repository or a metric directly, so the shape of a page never depends on the
shape of a table. Nothing here holds a connection: every function is given one
and leaves it open, which is what lets the UI cache a call on
:func:`sync_version` and re-run it on a fresh reader.

The name is historical: the manual-entry forms write here too. They write
through the ledger and the repositories like every importer, so a typed row and
an uploaded one are the same row — the only thing that tells them apart is a
``source`` of :data:`MANUAL_SOURCE` and a uuid ``external_id``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from yap.core import ledger as ledger_writer
from yap.core.db.connection import transaction as write_transaction
from yap.core.imports import (
    ImportPreview,
    ImportReport,
    detect_format,
    import_file,
    preview_import,
)
from yap.core.metrics import income as income_metrics
from yap.core.metrics import p2p as p2p_metrics
from yap.core.metrics.fx_matrix import (
    MissingFx,
    convert_at_date,
    daily_grid,
    to_display_matrix,
)
from yap.core.metrics.intervals import Delta, Interval, interval_delta, ref_date
from yap.core.metrics.positions import POSITION_COLUMNS, build_positions
from yap.core.metrics.returns import (
    MIN_HISTORY_DAYS,
    dietz,
    drawdown,
)
from yap.core.metrics.returns import (
    drawdown_series as _drawdown_series_fn,
)
from yap.core.metrics.returns import (
    total_value,
    twr_index,
    xirr,
)
from yap.core.metrics.returns import (
    xirr_trend as _xirr_trend_series,
)
from yap.core.metrics.splits import adjust_for_splits
from yap.core.metrics.series import (
    SeriesKey,
    price_matrix,
    snapshot_ids,
    snapshot_keys,
    valuation_frames,
    value_series_frame,
)
from yap.core.metrics.trading_calendar import (
    last_business_day,
    previous_business_day,
)
from yap.core.models import (
    DISPLAY_CURRENCIES,
    AssetClass,
    InsertResult,
    Ledger,
    LedgerRecord,
    NewAsset,
    PricePoint,
    PriceSource,
    TxType,
)

#: The transaction types read as XIRR cash flows -- identical to
#: core.models.INVESTED_TYPES, named locally so a reviewer sees the set
#: `returns()` actually uses without cross-referencing models.py.
from yap.core.models import INVESTED_TYPES as _RETURNS_INVESTED_TYPES
from yap.core.parsers.p2p import P2PTransaction
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import download_runs as download_runs_repo
from yap.core.repositories import fx as fx_repo
from yap.core.repositories import prices as prices_repo
from yap.core.repositories import splits as splits_repo
from yap.core.repositories import sync_runs as sync_runs_repo
from yap.core.repositories import transactions as transactions_repo

__all__ = [
    "DISPLAY_CURRENCIES",
    "MANUAL_SOURCE",
    "POSITION_COLUMNS",
    "PRICE_SERIES_COLUMNS",
    "Delta",
    "ImportPreview",
    "ImportReport",
    "Interval",
    "Ledger",
    "MissingFx",
    "Returns",
    "Staleness",
    "add_asset",
    "add_income",
    "add_p2p_transaction",
    "add_trade",
    "add_value_snapshot",
    "assets",
    "confirm_download",
    "detect_format",
    "download_status",
    "growth_series",
    "import_file",
    "income_series",
    "interval_delta",
    "is_stale",
    "last_business_day",
    "last_sync",
    "load_ledger",
    "newest_close",
    "outdated_values",
    "positions",
    "preview_import",
    "previous_business_day",
    "price_series",
    "returns",
    "staleness",
    "sync_version",
    "transactions",
    "value_series",
]

#: Everything typed into a form is stored under this source.
MANUAL_SOURCE = "manual"

_GROUPINGS: tuple[str, ...] = ("total", "asset_class", "asset")

PRICE_SERIES_COLUMNS: tuple[str, ...] = (
    "date",
    "price",
    "buy_quantity",
    "buy_price",
    "sell_quantity",
    "sell_price",
)


def load_ledger(
    conn: sqlite3.Connection, asset_class: AssetClass | None = None
) -> Ledger:
    """Load assets, transactions, prices and FX, the trades split-adjusted.

    Closes come split-adjusted from every price source, so the trades are put
    into the same units here, once, and every metric downstream multiplies
    like with like. ``transactions()`` still returns them as recorded.
    """
    asset_frame = assets_repo.fetch(conn, asset_class)
    asset_ids = (
        None if asset_class is None else [int(value) for value in asset_frame["id"]]
    )
    return Ledger(
        assets=asset_frame,
        transactions=adjust_for_splits(
            transactions_repo.fetch(conn, asset_class=asset_class),
            splits_repo.fetch(conn, asset_ids=asset_ids),
        ),
        prices=prices_repo.fetch(conn, asset_ids=asset_ids),
        fx=fx_repo.fetch(conn),
    )


def positions(
    conn: sqlite3.Connection,
    *,
    as_of: str,
    display_ccy: str,
    asset_class: AssetClass | None = None,
) -> pd.DataFrame:
    """Return the holdings table for ``as_of``, one row per asset.

    ``asset_class`` filters in :func:`load_ledger`, which is to say in SQL and
    once: ``build_positions`` would filter the same frame a second time, and
    two filters mean two places to get it wrong.

    Raises:
        MissingFx: a transaction or close has no rate on its day. The UI says
            so out loud; a silently zeroed holding would read as a real loss.
    """
    return build_positions(
        load_ledger(conn, asset_class), as_of=as_of, display_ccy=display_ccy
    )


#: What changes how much of a holding there is.
_MOVES_HOLDING = (TxType.BUY, TxType.SELL, TxType.PRINCIPAL_REPAYMENT)


def outdated_values(
    conn: sqlite3.Connection, *, as_of: str, asset_class: AssetClass | None = None
) -> list[int]:
    """Ids of holdings bought or sold since their value was last entered.

    A snapshot is the value of the whole holding, so it cannot follow a trade:
    value and profit are wrong until a newer one is entered. An asset with no
    snapshot at all is carried at cost, which does follow. A value entered the
    day of a trade is taken to include it: it is how the warning is cleared.
    """
    frame = assets_repo.fetch(conn, asset_class)
    snapshots = frame[frame["price_source"] == PriceSource.SNAPSHOT.value]["id"]
    if snapshots.empty:
        return []
    ledger = load_ledger(conn, asset_class)
    until = pd.Timestamp(as_of)

    def newest(rows: pd.DataFrame) -> pd.Series:
        days = pd.to_datetime(rows["date"])
        return days[days <= until].groupby(rows["asset_id"]).max()

    trades = ledger.transactions
    traded = newest(trades[trades["type"].astype(str).isin(_MOVES_HOLDING)])
    entered = newest(ledger.prices)
    return [
        int(key)
        for key in snapshots
        if key in traded.index and key in entered.index and traded[key] > entered[key]
    ]


def value_series(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    asset_class: AssetClass | None = None,
    asset_id: int | None = None,
    from_: str | None = None,
    to: str,
    by: str = "total",
) -> pd.DataFrame:
    """Return the daily ``value``/``net_invested``/``income_cum``/``pnl``/``is_snapshot`` series.

    ``by`` decides what the ``key`` column holds, and one series is one key:

    * ``"total"`` — the literal string ``"total"``, one series for everything;
    * ``"asset_class"`` — the class name (``"etf"``, ``"bond"``, …);
    * ``"asset"`` — the **asset id**, as an ``int``, so a caller can select
      lines with the ids it already has rather than by display name.

    The day grid always starts at the first transaction, even when ``from_``
    asks for a later window: the opening balance has to be accumulated — and
    converted at the rate of its own day — before the window can show what the
    position was worth. ``from_`` then clips the frame, and extends the grid
    backwards when it predates the first transaction.

    The grid is dense: every calendar day up to ``to`` carries a row, closes
    carried forward over the days nobody published one. A card measuring a
    short interval off this frame should therefore pass
    ``to = as_of = min(today, newest_close(conn))`` — see :func:`newest_close`
    — or its 1D change will be the difference between a forward-filled value
    and itself.

    ``is_snapshot`` is true for a key when any asset folded into it has
    ``price_source == PriceSource.SNAPSHOT`` — a forward-filled snapshot
    close has no day-over-day chain to measure, so ``growth_series()`` and
    ``drawdown_series()`` withhold a snapshot-tainted key's TWR/drawdown
    curve (all-NaN) rather than fabricate one from a stale-carried number.

    Raises:
        ValueError: ``by`` is not one of ``total``, ``asset_class``, ``asset``.
        MissingFx: a transaction or a held asset's close has no rate on its day.
    """
    if by not in _GROUPINGS:
        raise ValueError(
            f"Unsupported grouping {by!r}; expected one of {', '.join(_GROUPINGS)}"
        )

    ledger = load_ledger(conn, asset_class)
    if ledger.assets.empty:
        return _empty_value_series()

    end = pd.Timestamp(to).normalize()
    tx = _until(ledger.transactions, end)
    prices = _until(ledger.prices, end)
    if asset_id is not None:
        tx = tx[tx["asset_id"] == asset_id]
        prices = prices[prices["asset_id"] == asset_id]
    if tx.empty:
        return _empty_value_series()

    start = tx["date"].min()
    if from_ is not None:
        start = min(start, pd.Timestamp(from_).normalize())
    grid = daily_grid(start, end)
    cost, value = valuation_frames(
        ledger.assets, tx, prices, ledger.fx, grid=grid, display_ccy=display_ccy
    )

    keys = None if by == "total" else _keys(ledger, by)
    frame = value_series_frame(value, cost, keys=keys)
    tainted = snapshot_keys(value.columns, keys, snapshot_ids(ledger.assets))
    frame["is_snapshot"] = frame["key"].isin(tainted)
    if from_ is not None:
        frame = frame[frame["date"] >= pd.Timestamp(from_).normalize()].reset_index(
            drop=True
        )
    return frame


def _priced_only(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    to: str,
    asset_class: AssetClass | None,
    by: str,
) -> pd.DataFrame:
    """Return :func:`value_series`'s shape, restricted to non-snapshot assets.

    Fetches the per-asset series (``by="asset"``), drops every asset whose
    ``is_snapshot`` is true, then folds what's left the same way
    :func:`value_series` itself would for ``by`` -- ``"total"`` sums
    everything into one ``"total"`` key, ``"asset_class"`` sums per class via
    :func:`_keys`, ``"asset"`` is the filtered frame as-is. This is what lets
    a snapshot-tainted key (a Funds page, or the whole portfolio, with even
    one snapshot holding in it) fall back to a real TWR/drawdown curve over
    its *priced* holdings instead of going blank for all of them.

    Empty (the same zero-row shape :func:`value_series` returns for an empty
    scope) when nothing priced exists in this scope at all -- there is
    nothing to fall back to.

    A folded key (``"total"``/``"asset_class"``) also has its own *leading*
    all-zero rows dropped -- see :func:`_drop_leading_inactivity` -- so a key
    whose priced holdings started later than the scope's snapshot-tainted
    ones comes back genuinely shorter/later-starting, for a caller to
    reindex onto the full date range rather than treat as covering days its
    priced holdings never touched.
    """
    per_asset = value_series(
        conn, display_ccy=display_ccy, asset_class=asset_class, to=to, by="asset"
    )
    if per_asset.empty:
        return per_asset

    priced = per_asset[~per_asset["is_snapshot"]]
    if priced.empty:
        return _empty_value_series()
    if by == "asset":
        return priced.reset_index(drop=True)

    if by == "total":
        keyed = priced.assign(key="total")
    else:
        ledger = load_ledger(conn, asset_class)
        asset_keys = _keys(ledger, by)
        keyed = priced.assign(
            key=priced["key"].map(lambda asset_id: asset_keys.get(asset_id, "unknown"))
        )

    grouped = keyed.groupby(["date", "key"], as_index=False)[
        ["value", "net_invested", "income_cum", "pnl"]
    ].sum()
    grouped["is_snapshot"] = False
    trimmed = _drop_leading_inactivity(
        grouped.sort_values(["key", "date"], kind="stable")
    )
    return trimmed.sort_values(["date", "key"], kind="stable").reset_index(drop=True)


def _drop_leading_inactivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop each key's rows from before its own priced holdings existed.

    :func:`value_series`'s day grid always starts at the *scope*'s earliest
    transaction, not each key's own -- so a key folded from only some of the
    scope's assets (a snapshot-tainted key's priced-only fallback, built from
    the same shared grid) carries an all-zero row (``value == net_invested ==
    income_cum == 0``) for every day before its own first priced asset was
    bought. Left in, those rows would anchor :func:`twr_index` at a value of
    zero rather than at the day the priced holding actually began -- not
    wrong (``twr_index`` holds flat at 100 through an all-zero run rather
    than dividing by it) but not the same thing as covering that day either,
    and exactly what a caller must not present as history the priced-only
    fallback actually has an opinion about. Requires ``frame`` sorted by
    ``["key", "date"]``; a later zero-value stretch (a full round trip, sold
    and not yet rebought) is never dropped, only the leading one.
    """
    if frame.empty:
        return frame
    active = (
        (frame["value"] != 0.0)
        | (frame["net_invested"] != 0.0)
        | (frame["income_cum"] != 0.0)
    )
    covered = active.groupby(frame["key"], sort=False).cummax()
    return frame[covered]


def _priced_curve(
    group: pd.DataFrame,
    key_priced: pd.DataFrame,
    curve: Callable[[pd.Series], pd.Series],
) -> np.ndarray:
    """Return ``curve(twr_index(key_priced))`` reindexed onto ``group``'s dates.

    ``key_priced`` may start later, or cover fewer days, than ``group`` -- a
    priced asset bought after a snapshot asset already existed in the same
    scope. Reindexing (rather than assuming the two share an index) is what
    keeps this from fabricating a value for a day the priced-only series has
    no row for, or crashing on a length mismatch: those days come back NaN.
    """
    if key_priced.empty:
        return np.full(len(group), np.nan)
    key_priced = key_priced.sort_values("date", kind="stable")
    values = curve(twr_index(key_priced))
    aligned = pd.Series(
        values.to_numpy(), index=pd.DatetimeIndex(key_priced["date"])
    ).reindex(pd.DatetimeIndex(group["date"]))
    return aligned.to_numpy()


def _interim_cashflows(
    tx: pd.DataFrame, *, fx_matrix: pd.DataFrame
) -> list[tuple[pd.Timestamp, float]]:
    """Investor-perspective interim cashflows from already-filtered ``tx``.

    ``tx`` must already be filtered to INVESTED_TYPES. Terminal cashflow is
    NOT included -- callers append their own ``(as_of, total_value)``.

    `amount_display` keeps `transactions.amount`'s own sign (money leaving
    the investor -- a BUY, a FEE -- is stored negative; a SELL is stored
    positive), which is exactly xirr()'s investor-perspective cash-flow
    convention. No negation here: that would flip a BUY to a positive cash
    flow, the opposite of what xirr() expects.
    """
    converted = convert_at_date(tx, fx_matrix)
    return [
        (pd.Timestamp(row["date"]), float(row["amount_display"]))
        for _, row in converted.iterrows()
    ]


@dataclass(frozen=True, slots=True)
class Returns:
    """Time-aware return figures for one interval, one class (or the total).

    ``dietz_pct`` is always available once there is any history at all, and
    is never gated by a snapshot-priced asset, only by history length --
    same for ``xirr_annualized_pct``, gated below by
    :data:`yap.core.metrics.returns.MIN_HISTORY_DAYS` days.

    ``max_drawdown_pct`` and ``twr_annualized_pct`` fall back to the
    *priced-only* holdings when the scope includes a snapshot-priced asset (a
    forward-filled total-value close cannot support a daily chain-linked
    drawdown curve): see :func:`_priced_only`. They are ``None`` only when
    that fallback finds nothing priced at all in scope -- not merely because
    a snapshot asset is present -- or, for ``twr_annualized_pct``, also under
    ``MIN_HISTORY_DAYS`` days of history (measured against the *whole*
    scope's history, gating whether an annualised figure is shown at all).
    ``twr_annualized_pct`` itself is always annualised over its own curve's
    actual span -- the priced-only fallback's own first day to ``as_of`` when
    it applies, which can be later than the whole scope's first day -- never
    over a wider span than the number that curve actually covers.
    """

    dietz_pct: float | None
    twr_annualized_pct: float | None
    xirr_annualized_pct: float | None
    max_drawdown_pct: float | None
    days: int


def returns(
    conn: sqlite3.Connection,
    *,
    interval: Interval,
    as_of: str,
    display_ccy: str,
    asset_class: AssetClass | None = None,
) -> Returns:
    """Dietz, TWR-annualized, XIRR-annualized and max drawdown for ``interval``.

    ``interval``'s Dietz return is measured the same way
    :func:`interval_delta` anchors every other card -- the reference day is
    ``ref_date(as_of, interval)``, or the very first row for ``ALL``. XIRR and
    the TWR annualisation always use the *entire* available history (from the
    first transaction to ``as_of``), independent of ``interval``: an
    annualised rate is a property of the whole holding period, not of the
    card's currently selected window -- ``interval`` only changes which
    ``dietz_pct`` you get.

    Raises:
        MissingFx: a transaction or a held asset's close has no rate on its
            day (propagated from the same :func:`value_series` pipeline).
    """
    series = value_series(
        conn, display_ccy=display_ccy, asset_class=asset_class, to=as_of
    )
    if series.empty:
        return Returns(None, None, None, None, 0)

    frame = series.sort_values("date", kind="stable").reset_index(drop=True)
    end_ts = frame["date"].iloc[-1]
    start_ts = frame["date"].iloc[0]
    days = int((end_ts - start_ts).days)

    ref = ref_date(as_of=end_ts.date(), interval=interval)
    window_start_ts = start_ts if ref is None else max(start_ts, pd.Timestamp(ref))
    window = frame[frame["date"] >= window_start_ts]
    if len(window) > 1:
        window_flows = window["net_invested"].diff().fillna(0.0).iloc[1:]
        window_flows.index = window["date"].iloc[1:]
    else:
        window_flows = pd.Series(dtype="float64")
    dietz_pct = (
        dietz(
            window_flows,
            start=window["date"].iloc[0],
            end=window["date"].iloc[-1],
            start_value=float(total_value(window).iloc[0]),
            end_value=float(total_value(window).iloc[-1]),
        )
        if not window.empty
        else None
    )

    has_snapshot = bool(frame["is_snapshot"].any())
    twr_start_ts: pd.Timestamp | None
    if has_snapshot:
        priced = _priced_only(
            conn, display_ccy=display_ccy, to=as_of, asset_class=asset_class, by="total"
        )
        if priced.empty:
            index = pd.Series(dtype="float64")
            max_drawdown_pct = None
            twr_start_ts = None
        else:
            priced = priced.sort_values("date", kind="stable").reset_index(drop=True)
            index = twr_index(priced)
            max_drawdown_pct = drawdown(index)
            # The priced-only fallback can start later than the whole
            # scope's `start_ts` (a priced asset bought after a snapshot
            # asset already existed, see `_drop_leading_inactivity()`) --
            # its own annualisation must be measured over its own span, not
            # the untrimmed frame's, or it silently understates the rate.
            twr_start_ts = priced["date"].iloc[0]
    else:
        index = twr_index(frame)
        max_drawdown_pct = drawdown(index)
        twr_start_ts = start_ts

    twr_annualized_pct = None
    xirr_annualized_pct = None
    if days >= MIN_HISTORY_DAYS:
        if not index.empty and twr_start_ts is not None:
            twr_days = int((end_ts - twr_start_ts).days)
            first_value = float(index.iloc[0])
            last_value = float(index.iloc[-1])
            if first_value != 0 and twr_days > 0:
                twr_annualized_pct = (last_value / first_value) ** (
                    365.0 / twr_days
                ) - 1.0

        ledger = load_ledger(conn, asset_class)
        invested_tx = _until(ledger.transactions, pd.Timestamp(as_of).normalize())
        invested_tx = invested_tx[
            invested_tx["type"]
            .astype(str)
            .isin({item.value for item in _RETURNS_INVESTED_TYPES})
        ]
        fx_matrix = to_display_matrix(
            ledger.fx, daily_grid(start_ts, end_ts), display_ccy
        )
        cashflows = _interim_cashflows(invested_tx, fx_matrix=fx_matrix)
        cashflows.append((end_ts, float(total_value(frame).iloc[-1])))
        xirr_annualized_pct = xirr(cashflows)

    return Returns(
        dietz_pct, twr_annualized_pct, xirr_annualized_pct, max_drawdown_pct, days
    )


def growth_series(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    to: str,
    asset_class: AssetClass | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Return ``[date, key, index]``, one chain-linked TWR index per key.

    Shares :func:`value_series`'s grouping: ``by="total"`` gives one
    ``"total"`` key, ``"asset_class"``/``"asset"`` key on the class name or
    asset id. Each key's index starts at 100 on *its own* first day, so
    classes with different inception dates are each anchored at their own
    start rather than at a shared day none of them may have data for --
    except a snapshot-tainted key (any asset folded into it is
    ``price_source == PriceSource.SNAPSHOT``), whose index is instead built
    from that key's *priced-only* holdings (see :func:`_priced_only`),
    entirely ``NaN`` only when nothing priced exists in that key at all: a
    forward-filled snapshot close cannot support a daily chain-linked TWR
    curve, but the priced holdings sharing its key can still show one.
    """
    series = value_series(
        conn, display_ccy=display_ccy, asset_class=asset_class, to=to, by=by
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "index": pd.Series(dtype="float64"),
            }
        )

    priced_series = (
        _priced_only(
            conn, display_ccy=display_ccy, to=to, asset_class=asset_class, by=by
        )
        if bool(series["is_snapshot"].any())
        else pd.DataFrame()
    )

    parts = []
    for key, group in series.groupby("key", sort=True):
        if bool(group["is_snapshot"].iloc[0]):
            key_priced = (
                priced_series[priced_series["key"] == key]
                if not priced_series.empty
                else priced_series
            )
            index_values = _priced_curve(group, key_priced, lambda idx: idx)
        else:
            index_values = twr_index(group).to_numpy()
        parts.append(
            pd.DataFrame(
                {
                    "date": group["date"].to_numpy(),
                    "key": key,
                    "index": index_values,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def drawdown_series(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    to: str,
    asset_class: AssetClass | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Return ``[date, key, drawdown_pct]``, the running peak-to-trough drop
    of each key's own TWR index. Same grouping/anchoring as growth_series,
    including the priced-only fallback: a snapshot-tainted key's drawdown is
    computed off that key's priced-only holdings (matches growth_series'
    priced-only-index convention for the same key), entirely NaN only when
    nothing priced exists in that key at all."""
    series = value_series(
        conn, display_ccy=display_ccy, asset_class=asset_class, to=to, by=by
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "drawdown_pct": pd.Series(dtype="float64"),
            }
        )
    priced_series = (
        _priced_only(
            conn, display_ccy=display_ccy, to=to, asset_class=asset_class, by=by
        )
        if bool(series["is_snapshot"].any())
        else pd.DataFrame()
    )
    parts = []
    for key, group in series.groupby("key", sort=True):
        if bool(group["is_snapshot"].iloc[0]):
            key_priced = (
                priced_series[priced_series["key"] == key]
                if not priced_series.empty
                else priced_series
            )
            dd_values = _priced_curve(group, key_priced, _drawdown_series_fn)
        else:
            index = twr_index(group)
            dd_values = _drawdown_series_fn(index).to_numpy()
        parts.append(
            pd.DataFrame(
                {
                    "date": group["date"].to_numpy(),
                    "key": key,
                    "drawdown_pct": dd_values,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def xirr_trend(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    to: str,
    asset_class: AssetClass | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Return ``[date, key, xirr_pct]`` -- XIRR-to-date at every month-end.

    Each key's cashflow list is that key's own INVESTED_TYPES-filtered,
    FX-converted transactions -- isolated the same way :func:`growth_series`
    isolates each key's TWR index. Not gated by ``is_snapshot``, unlike
    :func:`drawdown_series` -- see :func:`yap.core.metrics.returns.xirr_trend`.
    """
    series = value_series(
        conn, display_ccy=display_ccy, asset_class=asset_class, to=to, by=by
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "xirr_pct": pd.Series(dtype="float64"),
            }
        )

    ledger = load_ledger(conn, asset_class)
    end = pd.Timestamp(to).normalize()
    tx = _until(ledger.transactions, end)
    tx = tx[
        tx["type"].astype(str).isin({item.value for item in _RETURNS_INVESTED_TYPES})
    ]
    fx_matrix = to_display_matrix(
        ledger.fx, daily_grid(series["date"].min(), end), display_ccy
    )

    parts = []
    for key, group in series.groupby("key", sort=True):
        if by == "asset":
            key_tx = tx[tx["asset_id"] == key]
        elif by == "asset_class":
            key_tx = tx[tx["asset_class"] == key]
        else:
            key_tx = tx
        cashflows = _interim_cashflows(key_tx, fx_matrix=fx_matrix)
        # A payout is part of the return the same day it lands, matching the
        # scalar xirr_annualized_pct terminal cashflow -- fold income into
        # value before it reaches xirr_trend().
        group = group.assign(value=total_value(group))
        trend = _xirr_trend_series(cashflows, group)
        trend["key"] = key
        parts.append(trend)
    return pd.concat(parts, ignore_index=True)[["date", "key", "xirr_pct"]]


def income_series(
    conn: sqlite3.Connection,
    *,
    display_ccy: str,
    asset_class: AssetClass | None = None,
    freq: str = "M",
) -> pd.DataFrame:
    """Return ``[date, key, income]`` per period, in the display currency.

    Every period is labelled with the day it starts, and a period nobody was
    paid in is absent rather than zero.

    Only the ``INCOME_TYPES`` rows are converted, and the day grid is built
    from those rows alone. A trade in a currency the FX table has no rate for
    is a real problem for the *value* chart, but it is not income and must not
    take the income chart down with it.

    Raises:
        ValueError: ``freq`` is not one of ``D``, ``M``, ``Q``, ``Y``.
        MissingFx: an income row has no rate on its day.
    """
    ledger = load_ledger(conn, asset_class)
    income = ledger.transactions
    if not income.empty:
        income = income[income["type"].astype(str).isin(income_metrics.INCOME_VALUES)]
    if income.empty:
        return income_metrics.income_frame(income, freq=freq)

    grid = daily_grid(income["date"].min(), income["date"].max())
    fx = to_display_matrix(ledger.fx, grid, display_ccy)
    return income_metrics.income_frame(convert_at_date(income, fx), freq=freq)


def price_series(
    conn: sqlite3.Connection,
    *,
    asset_id: int,
    display_ccy: str,
    from_: str,
    to: str,
) -> pd.DataFrame:
    """Return one asset's daily price with its BUY and SELL markers.

    ``price`` is the close carried forward onto every day of the window, and
    ``NaN`` before the asset's first close. The four marker columns hold a
    number only on the days something was traded, so a chart can drop the
    ``NaN`` rows and be left with exactly the trades.

    Raises:
        MissingFx: the asset has a close on a day with no rate for its currency.
    """
    grid = daily_grid(from_, to)
    fx = to_display_matrix(fx_repo.fetch(conn), grid, display_ccy)
    prices = _until(prices_repo.fetch(conn, asset_ids=[asset_id]), grid[-1])
    matrix = price_matrix(prices, fx, grid)

    frame = pd.DataFrame({"date": grid}).reset_index(drop=True)
    frame["price"] = (
        matrix[asset_id].to_numpy() if asset_id in matrix.columns else float("nan")
    )

    # Markers sit on a split-adjusted price line, so they are adjusted too.
    trades = _dated(
        adjust_for_splits(
            transactions_repo.fetch(
                conn,
                asset_id=asset_id,
                types=[TxType.BUY, TxType.SELL],
                since=from_,
                until=to,
            ),
            splits_repo.fetch(conn, asset_ids=[asset_id]),
        )
    )
    for side, prefix in ((TxType.BUY, "buy"), (TxType.SELL, "sell")):
        marks = _marks(trades[trades["type"] == side.value]).reindex(grid)
        frame[f"{prefix}_quantity"] = marks["quantity"].to_numpy()
        frame[f"{prefix}_price"] = marks["price"].to_numpy()
    return frame[list(PRICE_SERIES_COLUMNS)]


def transactions(
    conn: sqlite3.Connection,
    asset_class: AssetClass | None = None,
    asset_id: int | None = None,
    types: Sequence[TxType] | None = None,
    since: str | None = None,
    until: str | None = None,
) -> pd.DataFrame:
    """Return transactions, joined to their asset, oldest first.

    The four P2P ``extra`` fields — ``raw_type``, ``loan_id``, ``country``,
    ``loan_status`` — are unpacked into columns of their own for every row, so
    one table renders any class. The raw ``extra`` JSON stays alongside them.
    """
    frame = transactions_repo.fetch(
        conn,
        asset_class=asset_class,
        asset_id=asset_id,
        types=types,
        since=since,
        until=until,
    )
    return p2p_metrics.expand_extra(frame)


def assets(
    conn: sqlite3.Connection, asset_class: AssetClass | None = None
) -> pd.DataFrame:
    """Return the assets with ``extra`` parsed into an ``attrs`` dict column."""
    frame = assets_repo.fetch(conn, asset_class).copy()
    frame["attrs"] = pd.Series(
        [_json(value) for value in frame["extra"]], index=frame.index, dtype="object"
    )
    return frame


def last_sync(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return the last run, last success and last error per sync job."""
    return sync_runs_repo.last_runs(conn)


def download_status(conn: sqlite3.Connection, source: str) -> dict[str, Any]:
    """The sidebar's view of one broker's statement downloads.

    Keys: ``source``, ``running`` (a live run exists), ``last_downloaded_at``
    (UTC ``YYYY-MM-DD HH:MM:SS`` of the last run that produced a file, or
    ``None``) and ``latest`` -- the newest run as a dict, or ``None``.
    """
    try:
        latest = download_runs_repo.latest(conn, source)
        running = download_runs_repo.is_running(conn, source)
        last = download_runs_repo.last_downloaded_at(conn, source)
    except sqlite3.OperationalError:
        # A database from before schema version 3 has no download_runs table
        # yet; the first ``cli download`` migrates it. Until then: never run.
        latest, running, last = None, False, None
    return {
        "source": source,
        "running": running,
        "last_downloaded_at": last,
        "latest": (
            None
            if latest is None
            else {
                "id": latest.id,
                "status": latest.status,
                "started_at": latest.started_at,
                "finished_at": latest.finished_at,
                "date_from": latest.date_from,
                "date_to": latest.date_to,
                "file_path": latest.file_path,
                "preview": dict(latest.preview),
                "error": latest.error,
            }
        ),
    }


def confirm_download(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    symbol_map: Mapping[str, str] | None = None,
) -> ImportReport:
    """Back up the database and import a downloaded statement into the ledger."""
    # Imported here: the runner pulls in subprocess and zipfile, which no
    # read path needs.
    from yap.core.downloads.runner import confirm_import

    return confirm_import(conn, run_id, symbol_map=symbol_map)


def sync_version(conn: sqlite3.Connection) -> str:
    """Return a cheap cache key that changes whenever the data changes.

    Five parts, joined by colons: the newest ``sync_runs`` id, the newest
    ``transactions`` id, the number of closes, the newest ``prices.fetched_at``
    and the number of FX rates. An empty database is ``"0:0:0:0:0"``.

    The closes need both parts. A revised close — a corrected value snapshot,
    a provider re-sending its tail — replaces a row rather than adding one, so
    the count alone would not move; ``fetched_at`` is rewritten on every write
    and does.

    Assets are left out on purpose: an asset row alone moves no number on a
    page, and the transaction that gives it one bumps the key anyway.
    """
    parts: tuple[object, ...] = (
        sync_runs_repo.max_id(conn),
        transactions_repo.max_id(conn),
        prices_repo.count(conn),
        prices_repo.newest_fetched_at(conn) or 0,
        fx_repo.count(conn),
    )
    return ":".join(str(part) for part in parts)


def newest_close(conn: sqlite3.Connection) -> str | None:
    """Return the newest day ``prices`` holds a close for, or ``None``.

    This is the anchor a card should measure against. The daily series is a
    dense calendar grid — closes are carried forward over weekends, holidays
    and the evening before tonight's fetch — so a 1D delta taken at "today"
    compares a forward-filled value against itself and reports a flat zero.
    Passing ``as_of = min(today, newest_close(conn))`` makes the same card
    measure the last real move instead.
    """
    return prices_repo.newest_date(conn)


@dataclass(frozen=True, slots=True)
class Staleness:
    """Why the stored prices are behind the market.

    ``expected`` is the business day freshness was measured against, and
    ``newest_close`` the newest day ``prices`` actually holds (``None`` when
    the table is empty).
    """

    reason: Literal["no_prices", "behind", "no_successful_run"]
    newest_close: str | None
    expected: str


def staleness(conn: sqlite3.Connection, today: date) -> Staleness | None:
    """Return why the prices are stale, or ``None`` when they are fresh.

    Freshness is measured against :func:`previous_business_day`, not
    :func:`last_business_day`: today's close does not exist until this evening,
    so counting today would put a stale warning on every page every morning.

    Stale means either half of the promise is broken: the newest stored close
    is older than that day (``no_prices`` when there is none at all, otherwise
    ``behind``), or no ``prices`` sync has *succeeded* since it
    (``no_successful_run``). The second half matters on its own — a dead job
    leaves the closes it last fetched sitting there, looking perfectly current
    for the day they arrived, and says nothing about the ones that never will.

    A database with no prices at all is stale, which is also what a brand-new
    install wants to be told.
    """
    business_day = previous_business_day(today).isoformat()

    newest = prices_repo.newest_date(conn)
    if newest is None:
        return Staleness("no_prices", None, business_day)
    if newest < business_day:
        return Staleness("behind", newest, business_day)
    if not sync_runs_repo.succeeded_since(
        conn, sync_runs_repo.PRICES_JOB, business_day
    ):
        return Staleness("no_successful_run", newest, business_day)
    return None


def is_stale(conn: sqlite3.Connection, today: date) -> bool:
    """Return whether the prices the app is showing are behind the market.

    The rule lives in :func:`staleness`, which also says *why*; this is the
    yes/no the UI's badge asks for. Deriving it from the same call is what
    keeps the flag and the reason from ever disagreeing.
    """
    return staleness(conn, today) is not None


def add_asset(conn: sqlite3.Connection, new: NewAsset) -> int:
    """Create an asset from a form, or return the existing one's id."""
    with write_transaction(conn) as active:
        return assets_repo.get_or_create(active, new)


def add_trade(
    conn: sqlite3.Connection,
    *,
    asset_class: AssetClass,
    identifier: str,
    date: str,
    tx_type: TxType,
    amount: float,
    currency: str,
    quantity: float | None = None,
    price: float | None = None,
    name: str | None = None,
    isin: str | None = None,
    price_source: PriceSource = PriceSource.NONE,
    source_ref: str | None = None,
    extra: dict[str, Any] | None = None,
    asset_extra: dict[str, Any] | None = None,
) -> InsertResult:
    """Store a hand-entered BUY or SELL (or anything else with a quantity).

    ``amount`` is the gross, unsigned cash amount and ``quantity`` a magnitude:
    the ledger applies the sign convention, exactly as it does for an import.
    There is no ``fee`` argument — a fee is a second call with
    ``tx_type=TxType.FEE``, which is how every importer records one.

    The asset is created when ``(asset_class, identifier)`` is new and reused
    when it is not, so a form never has to know an id. ``extra`` is the
    transaction's own extra (stored on the row this call inserts); the asset's
    ``extra`` -- most importantly ``kind`` -- is ``asset_extra``, used only
    when the asset does not already exist.

    Raises:
        ValueError: ``asset_class`` or ``tx_type`` is not one the domain knows.
            A form hands over whatever was typed, and a bad value has to fail
            before the write rather than as a constraint violation inside it.
    """
    return ledger_writer.upsert_records(
        conn,
        [
            LedgerRecord(
                asset=NewAsset(
                    asset_class=AssetClass(asset_class),
                    identifier=identifier,
                    currency=currency,
                    isin=isin,
                    name=name,
                    price_source=PriceSource(price_source),
                    source_ref=source_ref,
                    extra=asset_extra,
                ),
                date=date,
                type=TxType(tx_type),
                amount=amount,
                currency=currency,
                external_id=_manual_id(),
                quantity=quantity,
                price=price,
                extra=extra,
            )
        ],
        source=MANUAL_SOURCE,
    )


def add_income(
    conn: sqlite3.Connection,
    *,
    asset_class: AssetClass,
    identifier: str,
    date: str,
    tx_type: TxType,
    amount: float,
    currency: str,
    name: str | None = None,
    isin: str | None = None,
    price_source: PriceSource = PriceSource.NONE,
    source_ref: str | None = None,
    extra: dict[str, Any] | None = None,
    asset_extra: dict[str, Any] | None = None,
) -> InsertResult:
    """Store a hand-entered dividend, interest payment or adjustment.

    A payment carries no units, so this is :func:`add_trade` without a quantity
    or a price; it exists as a name of its own because a form that asks for
    neither should not have to pass ``quantity=None``.
    """
    return add_trade(
        conn,
        asset_class=asset_class,
        identifier=identifier,
        date=date,
        tx_type=tx_type,
        amount=amount,
        currency=currency,
        name=name,
        isin=isin,
        price_source=price_source,
        source_ref=source_ref,
        extra=extra,
        asset_extra=asset_extra,
    )


def add_value_snapshot(
    conn: sqlite3.Connection,
    *,
    asset_class: AssetClass,
    identifier: str,
    date: str,
    value: float,
    currency: str,
    name: str | None = None,
    source_ref: str | None = None,
    extra: dict[str, Any] | None = None,
) -> int:
    """Store a hand-read total value (a fund with no unit price) as a price row.

    ``value`` is the whole position's worth, which is what a snapshot asset's
    ``close`` means — never a unit price. Re-entering a day overwrites it and
    only it: the point is written with both replace bounds set to the day
    itself, so a mistyped figure can be corrected without touching the days
    around it. The asset and the close commit together.

    Raises:
        ValueError: ``asset_class`` is not one the domain knows, or the asset
            already exists and is priced per unit. Storing a total as one of
            its closes would multiply it by the quantity held.
    """
    with write_transaction(conn) as active:
        _refuse_a_priced_asset(active, AssetClass(asset_class), identifier)
        asset_id = assets_repo.get_or_create(
            active,
            NewAsset(
                asset_class=AssetClass(asset_class),
                identifier=identifier,
                currency=currency,
                name=name,
                price_source=PriceSource.SNAPSHOT,
                source_ref=source_ref,
                extra=extra,
            ),
        )
        return prices_repo.upsert_many(
            active,
            [
                PricePoint(
                    asset_id=asset_id,
                    date=date,
                    close=value,
                    currency=currency,
                    source=MANUAL_SOURCE,
                )
            ],
            replace_from=date,
            replace_until=date,
            in_transaction=True,
        )


def add_p2p_transaction(
    conn: sqlite3.Connection,
    *,
    platform: str,
    date: str,
    raw_type: str,
    amount: float,
    currency: str = "EUR",
    loan_id: str | None = None,
    country: str | None = None,
    loan_status: str | None = None,
) -> InsertResult:
    """Store one hand-entered P2P movement, mapped like an uploaded one.

    ``raw_type`` is the platform's own label and ``amount`` the signed cash
    movement, exactly as a statement reports them: the row goes through
    :func:`yap.core.ledger.p2p_records`, so a typed row and an uploaded
    one agree on the platform asset and on the four ``extra`` fields.
    """
    # The id is filled in afterwards: p2p_records namespaces a platform's own
    # id with the platform name, and a manual uuid neither needs that nor may
    # lose the prefix that marks it as hand-entered.
    parsed = P2PTransaction(
        external_id="",
        date=date,
        tx_type=raw_type,
        amount=amount,
        currency=currency,
        loan_id=loan_id,
        country=country,
        loan_status=loan_status,
    )
    record = replace(
        ledger_writer.p2p_records([parsed], platform)[0], external_id=_manual_id()
    )
    return ledger_writer.upsert_records(conn, [record], source=MANUAL_SOURCE)


def _refuse_a_priced_asset(
    conn: sqlite3.Connection, asset_class: AssetClass, identifier: str
) -> None:
    """Raise unless ``identifier`` is unknown or already a snapshot asset."""
    stored = next(
        (
            asset
            for asset in assets_repo.list_assets(conn, asset_class)
            if asset.identifier == identifier
        ),
        None,
    )
    if stored is not None and stored.price_source is not PriceSource.SNAPSHOT:
        raise ValueError(
            f"asset {identifier} is priced per unit; "
            f"snapshots only apply to snapshot assets"
        )


def _manual_id() -> str:
    """Return an id no other row can carry, so a real repeat is kept."""
    return f"{MANUAL_SOURCE}:{uuid.uuid4()}"


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with its ``date`` column as midnight stamps."""
    if frame.empty:
        return frame
    return frame.assign(date=pd.to_datetime(frame["date"]).dt.normalize())


def _until(frame: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Return the rows of ``frame`` dated on or before ``end``."""
    dated = _dated(frame)
    if dated.empty:
        return dated
    return dated[dated["date"] <= end]


def _marks(trades: pd.DataFrame) -> pd.DataFrame:
    """Return one ``quantity``/``price`` row per day traded, indexed by day."""
    if trades.empty:
        return pd.DataFrame(
            {
                "quantity": pd.Series(dtype="float64"),
                "price": pd.Series(dtype="float64"),
            },
            index=pd.DatetimeIndex([], name="date"),
        )
    return trades.groupby("date").agg(
        quantity=("quantity", "sum"), price=("price", "last")
    )


def _keys(ledger: Ledger, by: str) -> dict[int, SeriesKey]:
    """Map every asset id onto the key its series is labelled with."""
    ids: list[int] = pd.to_numeric(ledger.assets["id"]).astype("int64").tolist()
    if by == "asset":
        return {asset_id: asset_id for asset_id in ids}
    names: list[str] = ledger.assets["asset_class"].astype(str).tolist()
    return dict(zip(ids, names, strict=True))


def _json(value: Any) -> dict[str, Any]:
    """Return one ``extra`` cell as a mapping; anything odd becomes ``{}``."""
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _empty_value_series() -> pd.DataFrame:
    """Return the zero-row frame, typed so a caller can chart it unchecked."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "key": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
            "net_invested": pd.Series(dtype="float64"),
            "income_cum": pd.Series(dtype="float64"),
            "pnl": pd.Series(dtype="float64"),
            "is_snapshot": pd.Series(dtype="bool"),
        }
    )
