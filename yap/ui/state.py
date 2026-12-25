"""Every read the UI performs, memoised on the api's sync_version.

The api object is passed as ``_api`` so Streamlit does not try to hash it; the
cache key is (sync_version, display currency, the remaining arguments). Any
write must call invalidate().
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from yap.core.metrics.intervals import ref_date
from yap.core.metrics.returns import (
    MIN_HISTORY_DAYS,
    dietz,
    drawdown,
    total_value,
    twr_index,
    xirr,
)
from yap.core.metrics.returns import (
    drawdown_series as drawdown_series_fn,
)

# Aliased, not imported bare: this module also defines its own top-level
# `def xirr_trend(api, ...)` public wrapper below. Importing the core
# function under the bare name `xirr_trend` would have that later
# module-level `def` rebind/shadow it in this module's global namespace --
# `_kind_xirr_trend()`'s call meant for the core function would then recurse
# into this module's own `xirr_trend(api, ...)` once the module finishes
# executing top-to-bottom (a TypeError from the wrong argument shape, or
# infinite recursion).
from yap.core.metrics.returns import (
    xirr_trend as _xirr_trend_core,
)
from yap.core.read_api import Returns as CoreReturns
from yap.ui.api import ReadApi, display_currencies

CCY_KEY = "display_ccy"
PAGES_KEY = "yap_pages"


def display_ccy() -> str:
    value = st.session_state.get(CCY_KEY) or display_currencies()[0]
    return str(value)


def today() -> date:
    return date.today()


def invalidate() -> None:
    """Drop every memoised read; call after a sync, an import or a form write."""
    st.cache_data.clear()


def _version(api: ReadApi) -> str:
    return api.sync_version()


@st.cache_data(show_spinner=False)
def _positions(
    _api: ReadApi, version: str, as_of: date, ccy: str, asset_class: str | None
) -> pd.DataFrame:
    return _api.positions(as_of=as_of, display_ccy=ccy, asset_class=asset_class)


@st.cache_data(show_spinner=False)
def _assets(_api: ReadApi, version: str, asset_class: str | None) -> pd.DataFrame:
    return _api.assets(asset_class=asset_class)


@st.cache_data(show_spinner=False)
def _value_series(
    _api: ReadApi,
    version: str,
    ccy: str,
    to: date,
    asset_class: str | None,
    asset_id: int | None,
    by: str,
) -> pd.DataFrame:
    return _api.value_series(
        display_ccy=ccy, asset_class=asset_class, asset_id=asset_id, to=to, by=by
    )


@st.cache_data(show_spinner=False)
def _transactions(
    _api: ReadApi, version: str, asset_class: str | None, asset_id: int | None
) -> pd.DataFrame:
    return _api.transactions(asset_class=asset_class, asset_id=asset_id)


@st.cache_data(show_spinner=False)
def _price_series(
    _api: ReadApi, version: str, asset_id: int, ccy: str, to: date
) -> pd.DataFrame:
    return _api.price_series(asset_id=asset_id, display_ccy=ccy, to=to)


@st.cache_data(show_spinner=False)
def _income_series(
    _api: ReadApi, version: str, ccy: str, asset_class: str | None
) -> pd.DataFrame:
    return _api.income_series(display_ccy=ccy, asset_class=asset_class)


@st.cache_data(show_spinner=False)
def _last_sync(_api: ReadApi, version: str) -> pd.DataFrame:
    return _api.last_sync()


def assets(api: ReadApi, *, asset_class: str | None = None) -> pd.DataFrame:
    return _assets(api, _version(api), asset_class)


def asset_ids(
    api: ReadApi,
    *,
    asset_class: str,
    kind: str | tuple[str, ...] | None = None,
) -> list[int]:
    """Asset ids of one class, optionally narrowed to one or more ``extra.kind``.

    ``kind`` may be a single kind string or a tuple of kinds a page claims
    together (e.g. the Funds page claims every snapshot-valued kind).
    """
    frame = assets(api, asset_class=asset_class)
    if frame.empty:
        return []
    if kind is None:
        return [int(value) for value in frame["id"]]
    kinds = (kind,) if isinstance(kind, str) else tuple(kind)
    matching = frame[
        frame["attrs"].apply(lambda attrs: dict(attrs or {}).get("kind") in kinds)
    ]
    return [int(value) for value in matching["id"]]


def positions(
    api: ReadApi,
    *,
    as_of: date,
    ccy: str,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    frame = _positions(api, _version(api), as_of, ccy, asset_class)
    if kind is None or frame.empty or asset_class is None:
        return frame
    keep = asset_ids(api, asset_class=asset_class, kind=kind)
    return frame[frame["asset_id"].isin(keep)].reset_index(drop=True)


def value_series(
    api: ReadApi,
    *,
    ccy: str,
    to: date,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
    asset_id: int | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Value/invested/P/L over time.

    A ``kind`` filter cannot be pushed into core (the schema has one 'fund'
    class), so those pages ask for per-asset series and fold them here.
    """
    if kind is None or asset_class is None:
        return _value_series(api, _version(api), ccy, to, asset_class, asset_id, by)

    keep = asset_ids(api, asset_class=asset_class, kind=kind)
    frame = _value_series(api, _version(api), ccy, to, asset_class, None, "asset")
    if frame.empty:
        return frame
    frame = frame[frame["key"].isin(keep)]
    if by == "asset":
        return frame.reset_index(drop=True)

    base_key = asset_class if by == "asset_class" else "total"
    is_snapshot = frame["is_snapshot"]
    fold_key: str | pd.Series
    if bool(is_snapshot.any()) and not bool(is_snapshot.all()):
        fold_key = is_snapshot.map({True: f"{base_key}:snapshot", False: base_key})
    else:
        fold_key = base_key
    folded = (
        frame.assign(key=fold_key)
        .groupby(["date", "key"], as_index=False)
        .agg(
            value=("value", "sum"),
            net_invested=("net_invested", "sum"),
            income_cum=("income_cum", "sum"),
            pnl=("pnl", "sum"),
            is_snapshot=("is_snapshot", "any"),
        )
        .sort_values(["date", "key"], kind="stable")
        .reset_index(drop=True)
    )
    return folded[
        ["date", "key", "value", "net_invested", "income_cum", "pnl", "is_snapshot"]
    ]


def transactions(
    api: ReadApi, *, asset_class: str | None = None, asset_id: int | None = None
) -> pd.DataFrame:
    return _transactions(api, _version(api), asset_class, asset_id)


def price_series(api: ReadApi, *, asset_id: int, ccy: str, to: date) -> pd.DataFrame:
    return _price_series(api, _version(api), asset_id, ccy, to)


def income_series(
    api: ReadApi, *, ccy: str, asset_class: str | None = None
) -> pd.DataFrame:
    return _income_series(api, _version(api), ccy, asset_class)


def last_sync(api: ReadApi) -> pd.DataFrame:
    return _last_sync(api, _version(api))


@st.cache_data(show_spinner=False)
def _returns(
    _api: ReadApi,
    version: str,
    interval: Any,
    as_of: date,
    ccy: str,
    asset_class: str | None,
) -> Any:
    return _api.returns(
        interval=interval, as_of=as_of, display_ccy=ccy, asset_class=asset_class
    )


@st.cache_data(show_spinner=False)
def _growth_series(
    _api: ReadApi, version: str, ccy: str, to: date, asset_class: str | None, by: str
) -> pd.DataFrame:
    return _api.growth_series(display_ccy=ccy, to=to, asset_class=asset_class, by=by)


@st.cache_data(show_spinner=False)
def _drawdown_series(
    _api: ReadApi, version: str, ccy: str, to: date, asset_class: str | None, by: str
) -> pd.DataFrame:
    return _api.drawdown_series(display_ccy=ccy, to=to, asset_class=asset_class, by=by)


@st.cache_data(show_spinner=False)
def _xirr_trend(
    _api: ReadApi, version: str, ccy: str, to: date, asset_class: str | None, by: str
) -> pd.DataFrame:
    return _api.xirr_trend(display_ccy=ccy, to=to, asset_class=asset_class, by=by)


def returns(
    api: ReadApi,
    *,
    interval: Any,
    as_of: date,
    ccy: str,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
) -> Any:
    """Dietz/TWR/XIRR/drawdown, optionally narrowed to one or more ``kind``.

    ``core.read_api.returns()`` only scopes by ``asset_class`` -- it cannot see
    ``kind`` -- so a ``kind`` filter is computed here instead, on the same
    kind-filtered series :func:`value_series` already produces, replicating
    ``core.read_api.returns()``'s own Dietz-window and XIRR logic against it.
    """
    if kind is None or asset_class is None:
        return _returns(api, _version(api), interval, as_of, ccy, asset_class)
    return _kind_returns(api, interval, as_of, ccy, asset_class, kind)


def _kind_returns(
    api: ReadApi,
    interval: Any,
    as_of: date,
    ccy: str,
    asset_class: str,
    kind: str | tuple[str, ...],
) -> CoreReturns:
    series = value_series(
        api, ccy=ccy, to=as_of, asset_class=asset_class, kind=kind, by="total"
    )
    if series.empty:
        return CoreReturns(None, None, None, None, 0)

    frame = (
        series.groupby("date", as_index=False)
        .sum(numeric_only=True)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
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

    priced = (
        series[series["key"] == "total"]
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
    if priced.empty or bool(priced["is_snapshot"].any()):
        index = pd.Series(dtype="float64")
        max_drawdown_pct = None
    else:
        index = twr_index(priced)
        max_drawdown_pct = drawdown(index)

    twr_annualized_pct = None
    xirr_annualized_pct = None
    if days >= MIN_HISTORY_DAYS:
        if not index.empty:
            first_value = float(index.iloc[0])
            last_value = float(index.iloc[-1])
            if first_value != 0 and days > 0:
                twr_annualized_pct = (last_value / first_value) ** (365.0 / days) - 1.0

        # net_invested's day-over-day diff is already the FX-converted,
        # kind-filtered cost-basis effect of that day's transactions (see
        # core.metrics.series.cost_basis_series: invested_delta =
        # -amount_display over INVESTED_TYPES), so its negation is exactly
        # the investor-perspective cash flow xirr() wants -- without
        # re-deriving FX rates or re-filtering transactions here, which
        # state.py has no access to (only a ReadApi, never a raw connection).
        flow_dates = frame["date"].to_numpy()
        flow_amounts = frame["net_invested"].diff().fillna(0.0).to_numpy()
        cashflows = [
            (pd.Timestamp(flow_dates[i]), -float(flow_amounts[i]))
            for i in range(len(flow_amounts))
            if float(flow_amounts[i]) != 0.0
        ]
        cashflows.append((end_ts, float(total_value(frame).iloc[-1])))
        xirr_annualized_pct = xirr(cashflows)

    return CoreReturns(
        dietz_pct, twr_annualized_pct, xirr_annualized_pct, max_drawdown_pct, days
    )


def growth_series(
    api: ReadApi,
    *,
    ccy: str,
    to: date,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Chain-linked TWR index per key, optionally narrowed to one or more ``kind``.

    Same rationale as :func:`returns`: ``core.read_api.growth_series()`` cannot
    see ``kind``, so a ``kind`` filter runs :func:`twr_index` directly on the
    already kind-filtered series from :func:`value_series`.
    """
    if kind is None or asset_class is None:
        return _growth_series(api, _version(api), ccy, to, asset_class, by)

    series = value_series(
        api, ccy=ccy, to=to, asset_class=asset_class, kind=kind, by=by
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "index": pd.Series(dtype="float64"),
            }
        )

    parts = []
    for key, group in series.groupby("key", sort=True):
        if bool(group["is_snapshot"].any()):
            index_values = np.full(len(group), np.nan)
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
    api: ReadApi,
    *,
    ccy: str,
    to: date,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Running peak-to-trough drop of each key's own TWR index, optionally
    narrowed to one or more ``kind``.

    Same rationale as :func:`growth_series`: ``core.read_api.drawdown_series()``
    cannot see ``kind``, so a ``kind`` filter runs :func:`drawdown_series_fn`
    directly on the already kind-filtered series from :func:`value_series`.
    """
    if kind is None or asset_class is None:
        return _drawdown_series(api, _version(api), ccy, to, asset_class, by)

    series = value_series(
        api, ccy=ccy, to=to, asset_class=asset_class, kind=kind, by=by
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "drawdown_pct": pd.Series(dtype="float64"),
            }
        )

    parts = []
    for key, group in series.groupby("key", sort=True):
        if bool(group["is_snapshot"].any()):
            dd_values = np.full(len(group), np.nan)
        else:
            index = twr_index(group)
            dd_values = drawdown_series_fn(index).to_numpy()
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
    api: ReadApi,
    *,
    ccy: str,
    to: date,
    asset_class: str | None = None,
    kind: str | tuple[str, ...] | None = None,
    by: str = "total",
) -> pd.DataFrame:
    """Expanding-window XIRR-to-date at every month-end, optionally narrowed
    to one or more ``kind``.

    Same rationale as :func:`returns`/:func:`growth_series`: ``core.read_api.
    xirr_trend()`` cannot see ``kind``, so a ``kind`` filter is computed here
    instead, mirroring :func:`_kind_returns`'s own net_invested-diff cashflow
    approach. Not gated by ``is_snapshot`` -- no day-over-day chain
    dependency, same reasoning as the ungated scalar ``xirr_annualized_pct``;
    do not add a snapshot check here.
    """
    if kind is None or asset_class is None:
        return _xirr_trend(api, _version(api), ccy, to, asset_class, by)
    return _kind_xirr_trend(api, to, ccy, asset_class, kind)


def _kind_xirr_trend(
    api: ReadApi,
    to: date,
    ccy: str,
    asset_class: str,
    kind: str | tuple[str, ...],
) -> pd.DataFrame:
    series = value_series(
        api, ccy=ccy, to=to, asset_class=asset_class, kind=kind, by="total"
    )
    if series.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "key": pd.Series(dtype="object"),
                "xirr_pct": pd.Series(dtype="float64"),
            }
        )
    # A mixed snapshot/priced kind comes back split into "total"/"total:
    # snapshot" (one row per date per key, see value_series()) -- collapsed
    # back into one true total here, the same way _kind_returns() does,
    # before building cashflows/value. xirr_trend has no is_snapshot gate
    # (no day-over-day chain dependency), so unlike growth_series/
    # drawdown_series it never needs to keep the split apart.
    frame = (
        series.groupby("date", as_index=False)
        .sum(numeric_only=True)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
    flow_dates = frame["date"].to_numpy()
    flow_amounts = frame["net_invested"].diff().fillna(0.0).to_numpy()
    cashflows = [
        (pd.Timestamp(flow_dates[i]), -float(flow_amounts[i]))
        for i in range(len(flow_amounts))
        if float(flow_amounts[i]) != 0.0
    ]
    # A payout is part of the return the same day it lands, matching the
    # scalar xirr_annualized_pct terminal cashflow -- fold income into value
    # before it reaches the core xirr_trend() function.
    frame = frame.assign(value=total_value(frame))
    trend = _xirr_trend_core(cashflows, frame)
    trend["key"] = "total"
    return trend[["date", "key", "xirr_pct"]]


def label_growth_keys(df: pd.DataFrame, *, label: str) -> pd.DataFrame:
    """Rename a growth_series() split ('<key>:snapshot' alongside the base
    key) to `label` / `f"{label} (snapshot)"` for the chart legend. A no-op
    for a page that was never split."""
    if df.empty:
        return df
    is_snap = df["key"].astype(str).str.endswith(":snapshot")
    if not bool(is_snap.any()):
        return df
    out = df.copy()
    out["key"] = is_snap.map({True: f"{label} (snapshot)", False: label})
    return out
