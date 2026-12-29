"""The one page every asset class uses. Class differences live in classes.py."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from yap.core.metrics.fx_matrix import MissingFx
from yap.core.metrics.returns import monthly_returns
from yap.core.models import INVESTED_TYPES
from yap.ui import format as fmt, intervals, state, sync_status, theme
from yap.ui.api import ReadApi
from yap.ui.classes import AssetClassConfig, PageContext
from yap.ui.components import cards, charts, tables
from yap.ui.intervals import Interval

TAB_LABELS = ("Overview", "Holdings", "Transactions", "Add / Import")


def _folded_total(series: pd.DataFrame) -> pd.DataFrame:
    """Fold a (possibly split) series back to one row per day, keyed ``"total"``.

    A mixed snapshot/priced page's ``value_series()`` can carry two keys per
    date (``"total"`` and ``"total:snapshot"``, see ``state.value_series``'s
    split). ``core.read_api.interval_delta()`` requires exactly one key per
    frame, and :func:`yap.core.metrics.returns.monthly_returns` is not
    key-aware -- on a two-key frame it can silently pair rows from different
    keys within one calendar month. Both callers want this page's *combined*
    value/P&L regardless of the internal TWR/drawdown split, so the frame is
    always folded back to a single ``"total"`` key first. A no-op for a page
    that was never split (it already has one row per date).
    """
    if series.empty:
        return series
    folded = (
        series.groupby("date", as_index=False)
        .sum(numeric_only=True)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
    folded["key"] = "total"
    return folded


def headline_values(
    positions: pd.DataFrame, cfg: AssetClassConfig
) -> tuple[float, float, float, float]:
    """(value, invested, P/L, income) for the four cards above the tabs."""
    if positions.empty:
        return 0.0, 0.0, 0.0, 0.0
    value = float(positions["value"].sum())
    invested = float(positions["net_invested"].sum())
    income = float(positions["income"].sum())
    if cfg.headline_pl == "income":
        pnl = income
    elif cfg.headline_pl == "pl":
        pnl = value - invested
    else:  # pl_plus_income
        pnl = value - invested + income
    return value, invested, pnl, income


def _booked_until(
    api: ReadApi, cfg: AssetClassConfig, *, as_of: date, today: date
) -> date:
    """``as_of``, or the day of a transaction recorded after it, up to today."""
    frame = api.transactions(asset_class=cfg.asset_class)
    if frame.empty:
        return as_of
    days = pd.to_datetime(frame["date"])
    days = days[days <= pd.Timestamp(today)]
    return as_of if days.empty else max(as_of, days.max().date())


def render_asset_page(
    cfg: AssetClassConfig, api: ReadApi, *, today: date | None = None
) -> None:
    theme.install()
    today_val = today or state.today()
    # Anchor the interval on the newest close, not on today: without this,
    # every "1 day" figure reads as zero change until the evening sync lands.
    newest = api.newest_close()
    as_of = min(today_val, newest) if newest else today_val
    # Charts and per-holding figures run on to what was booked since. The
    # change and return cards above them stay on the newest close, and the
    # holdings are valued today, at the same rates as the Portfolio page.
    booked = _booked_until(api, cfg, as_of=as_of, today=today_val)
    ccy = state.display_ccy()

    st.title(cfg.label)
    sync_status.badge(api)
    sync_status.stale_warning(api, today=as_of)
    interval = intervals.interval_control()

    try:
        positions = state.positions(
            api, as_of=today_val, ccy=ccy, asset_class=cfg.asset_class, kind=cfg.kind
        )
        series = state.value_series(
            api, ccy=ccy, to=booked, asset_class=cfg.asset_class, kind=cfg.kind
        )
        class_returns = state.returns(
            api,
            interval=interval,
            as_of=as_of,
            ccy=ccy,
            asset_class=cfg.asset_class,
            kind=cfg.kind,
        )
    except MissingFx as e:
        sync_status.missing_fx(e)
        (add_tab,) = st.tabs(["Add / Import"])
        with add_tab:
            ctx = PageContext(
                cfg=cfg,
                api=api,
                ccy=ccy,
                today=booked,
                interval=interval,
                positions=pd.DataFrame(),
            )
            render_add_tab(ctx)
        return

    priced = series if series.empty else series[series["date"] <= pd.Timestamp(as_of)]
    delta = (
        api.interval_delta(_folded_total(priced), interval=interval, as_of=as_of)
        if not priced.empty
        else None
    )
    is_split = not series.empty and bool(
        series["key"].astype(str).str.endswith(":snapshot").any()
    )
    is_wholly_snapshot = (
        not series.empty and not is_split and bool(series["is_snapshot"].any())
    )
    sync_status.outdated_warning(
        api, positions, as_of=today_val, asset_class=cfg.asset_class
    )
    value, invested, pnl, income = headline_values(positions, cfg)
    cards.metric_row(
        cards.headline_cards(
            ccy=ccy,
            interval_label=interval.value,
            value=value,
            invested=invested,
            pnl=pnl,
            income=income,
            income_label=cfg.income_label,
            delta=delta,
            returns=class_returns,
        )
    )
    if is_split:
        st.caption(
            f"{cfg.label}'s Ann. (TWR), drawdown and this page's growth chart "
            "reflect only its priced holdings -- snapshot-valued holdings "
            "have no daily price to chart."
        )
    elif is_wholly_snapshot:
        st.caption(
            f"{cfg.label}'s Ann. (TWR), drawdown and this page's growth "
            "chart aren't available -- every holding here is snapshot-valued "
            "(no daily price to trend)."
        )

    ctx = PageContext(
        cfg=cfg, api=api, ccy=ccy, today=booked, interval=interval, positions=positions
    )

    if positions.empty:
        st.info(cfg.empty_hint)
        (add_tab,) = st.tabs(["Add / Import"])
        with add_tab:
            render_add_tab(ctx)
        return

    overview, holdings, transactions, add = st.tabs(list(TAB_LABELS))
    with overview:
        render_overview_tab(ctx, series)
    with holdings:
        render_holdings_tab(ctx)
    with transactions:
        render_transactions_tab(ctx)
    with add:
        render_add_tab(ctx)


def render_overview_tab(ctx: PageContext, series: pd.DataFrame) -> None:
    charts.show(
        charts.value_pl_chart(
            series, ccy=ctx.ccy, title=f"{ctx.cfg.value_label} and P/L"
        ),
        key=f"{ctx.cfg.key}_value_pl",
    )
    growth = state.growth_series(
        ctx.api,
        ccy=ctx.ccy,
        to=ctx.today,
        asset_class=ctx.cfg.asset_class,
        kind=ctx.cfg.kind,
    )
    growth = state.label_growth_keys(growth, label=ctx.cfg.label)
    charts.show(
        charts.growth_chart(growth, title=f"{ctx.cfg.label} growth of 100"),
        key=f"{ctx.cfg.key}_growth",
    )
    xirr_trend = state.xirr_trend(
        ctx.api,
        ccy=ctx.ccy,
        to=ctx.today,
        asset_class=ctx.cfg.asset_class,
        kind=ctx.cfg.kind,
    )
    xirr_trend = state.label_growth_keys(xirr_trend, label=ctx.cfg.label)
    xirr_trend_display = xirr_trend.assign(xirr_pct=xirr_trend["xirr_pct"] * 100.0)
    charts.show(
        charts.xirr_trend_chart(
            xirr_trend_display, title=f"{ctx.cfg.label} XIRR (annualized)"
        ),
        key=f"{ctx.cfg.key}_xirr_trend",
    )
    dd = state.drawdown_series(
        ctx.api,
        ccy=ctx.ccy,
        to=ctx.today,
        asset_class=ctx.cfg.asset_class,
        kind=ctx.cfg.kind,
    )
    dd = state.label_growth_keys(dd, label=ctx.cfg.label)
    dd_display = dd.assign(drawdown_pct=dd["drawdown_pct"] * 100.0)
    charts.show(
        charts.drawdown_chart(dd_display, title=f"{ctx.cfg.label} drawdown"),
        key=f"{ctx.cfg.key}_drawdown",
    )
    monthly = monthly_returns(_folded_total(series))
    monthly_display = monthly.assign(return_pct=monthly["return_pct"] * 100.0)
    charts.show(
        charts.bar_monthly(
            monthly_display,
            x="date",
            y="return_pct",
            title=f"{ctx.cfg.label} monthly return",
            y_title="Return (%)",
        ),
        key=f"{ctx.cfg.key}_monthly_return",
    )
    for panel in ctx.cfg.extra_panels:
        panel(ctx)


def render_holdings_tab(ctx: PageContext) -> None:
    selected = tables.positions_table(
        ctx.positions,
        ccy=ctx.ccy,
        identifier_label=ctx.cfg.identifier_label,
        key=f"{ctx.cfg.key}_positions",
    )
    matching = (
        ctx.positions[ctx.positions["asset_id"] == selected]
        if selected is not None
        else ctx.positions.iloc[0:0]
    )
    if matching.empty:
        st.caption("Select a row to see one holding in detail.")
        return

    row = matching.iloc[0]
    asset_id = int(row["asset_id"])
    label = fmt.label_with_ticker(str(row["name"]), str(row["identifier"]))
    st.subheader(fmt.plain(label))

    # xirr_pct is class-level, not truly per-asset: core.read_api.returns()
    # only supports asset_class scoping, not asset_id scoping.
    asset_returns = state.returns(
        ctx.api,
        interval=Interval.ALL,
        as_of=ctx.today,
        ccy=ctx.ccy,
        asset_class=ctx.cfg.asset_class,
        kind=ctx.cfg.kind,
    )
    income_tx = state.transactions(ctx.api, asset_id=asset_id)
    yield_on_cost = None
    asset_ccy = row["price_currency"]
    if asset_ccy and not income_tx.empty:
        # row["net_invested"] is in the DISPLAY currency (positions() already
        # converted it); the income transactions summed below are each in
        # their OWN native currency, unconverted (see ReadApi.transactions).
        # Mixing the two would silently divide a native-currency income sum
        # by a display-currency cost basis, so both sides of the ratio are
        # instead kept in the asset's own native currency: only this asset's
        # own transactions, in its own quote currency, are used for both the
        # income numerator and the cost-basis denominator.
        native = income_tx[income_tx["currency"] == str(asset_ccy)]
        if not native.empty:
            since = pd.Timestamp(ctx.today - timedelta(days=365))
            dates = pd.to_datetime(native["date"])
            recent_income = native[
                native["type"].isin(["DIVIDEND", "INTEREST", "ADJUSTMENT"])
                & (dates >= since)
            ]
            income_12m = (
                float(recent_income["amount"].sum()) if not recent_income.empty else 0.0
            )
            invested_rows = native[
                native["type"].isin([item.value for item in INVESTED_TYPES])
            ]
            cost_native = (
                -float(invested_rows["amount"].sum())
                if not invested_rows.empty
                else 0.0
            )
            if cost_native > 0:
                yield_on_cost = income_12m / cost_native

    cards.metric_row(
        cards.holding_cards(
            row,
            ccy=ctx.ccy,
            xirr_pct=asset_returns.xirr_annualized_pct,
            yield_on_cost_pct=yield_on_cost,
        )
    )

    if ctx.cfg.has_market_price:
        prices = state.price_series(
            ctx.api, asset_id=asset_id, ccy=ctx.ccy, to=ctx.today
        )
        charts.show(
            charts.price_with_trades(prices, ccy=ctx.ccy, name=str(row["identifier"])),
            key=f"{ctx.cfg.key}_price_{asset_id}",
        )

    asset_series = state.value_series(
        ctx.api, ccy=ctx.ccy, to=ctx.today, asset_id=asset_id, by="asset"
    )
    charts.show(
        charts.value_pl_chart(
            asset_series, ccy=ctx.ccy, title=f"{row['identifier']} value and P/L"
        ),
        key=f"{ctx.cfg.key}_value_{asset_id}",
    )

    for panel in ctx.cfg.holding_panels:
        panel(ctx, asset_id)


def filter_transactions(
    tx: pd.DataFrame,
    *,
    types: list[str],
    assets: list[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Apply the Transactions tab's three filters. An empty list means 'no filter'."""
    if tx.empty:
        return tx
    frame = tx.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    kinds = (
        frame["raw_type"].fillna(frame["type"])
        if "raw_type" in frame.columns
        else frame["type"]
    )
    if types:
        frame = frame[kinds.isin(types)]
    if assets:
        frame = frame[frame["identifier"].isin(assets)]
    mask = (frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))
    return frame[mask].reset_index(drop=True)


def render_transactions_tab(ctx: PageContext) -> None:
    tx = state.transactions(ctx.api, asset_class=ctx.cfg.asset_class)
    if ctx.cfg.kind is not None and not tx.empty:
        keep = state.asset_ids(
            ctx.api, asset_class=ctx.cfg.asset_class, kind=ctx.cfg.kind
        )
        tx = tx[tx["asset_id"].isin(keep)]

    if tx.empty:
        st.info("No transactions yet.")
        return

    kinds = (
        tx["raw_type"].fillna(tx["type"]) if "raw_type" in tx.columns else tx["type"]
    )
    dates = pd.to_datetime(tx["date"])
    first = dates.min().date()
    last = dates.max().date()

    left, middle, right = st.columns(3)
    with left:
        types = st.multiselect(
            "Type", sorted(set(kinds)), default=[], key=f"{ctx.cfg.key}_tx_types"
        )
    with middle:
        assets = st.multiselect(
            "Asset",
            sorted(set(tx["identifier"])),
            default=[],
            key=f"{ctx.cfg.key}_tx_assets",
        )
    with right:
        window = st.date_input(
            "Date range",
            value=(first, last),
            min_value=first,
            max_value=last,
            key=f"{ctx.cfg.key}_tx_dates",
        )

    start, end = (
        window if isinstance(window, tuple) and len(window) == 2 else (first, last)
    )
    filtered = filter_transactions(tx, types=types, assets=assets, start=start, end=end)
    tables.transactions_table(filtered, ccy=ctx.ccy, key=f"{ctx.cfg.key}_transactions")
    st.download_button(
        "Download CSV",
        data=tables.to_csv(tables.transactions_view(filtered)),
        file_name=f"yap-{ctx.cfg.slug}-transactions.csv",
        mime="text/csv",
        key=f"{ctx.cfg.key}_tx_csv",
    )


def render_add_tab(ctx: PageContext) -> None:
    from yap.ui.import_page import import_widget

    if ctx.cfg.add_record_form is not None:
        ctx.cfg.add_record_form(ctx)
    if ctx.cfg.import_platforms:
        st.subheader("Import a statement")
        import_widget(
            ctx.api,
            platforms=ctx.cfg.import_platforms,
            key_prefix=f"{ctx.cfg.key}_import",
        )
