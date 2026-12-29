"""The landing page: portfolio totals, one chart, allocation and a class table."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from yap.core.metrics.fx_matrix import MissingFx
from yap.core.metrics.intervals import Interval
from yap.core.metrics.returns import monthly_returns
from yap.ui import intervals, state, sync_status, theme
from yap.ui.api import ReadApi
from yap.ui.classes import CONFIGS
from yap.ui.components import cards, charts, tables

SPARK_DAYS = 90


def summary_rows(api: ReadApi, *, ccy: str, as_of: date) -> list[tables.SummaryRow]:
    """One row per configured asset-class page, in dashboard order."""
    positions = state.positions(api, as_of=as_of, ccy=ccy)
    total = float(positions["value"].sum()) if not positions.empty else 0.0

    rows: list[tables.SummaryRow] = []
    for cfg in CONFIGS:
        subset = state.positions(
            api, as_of=as_of, ccy=ccy, asset_class=cfg.asset_class, kind=cfg.kind
        )
        value = float(subset["value"].sum()) if not subset.empty else 0.0
        invested = float(subset["net_invested"].sum()) if not subset.empty else 0.0
        income = float(subset["income"].sum()) if not subset.empty else 0.0
        pnl = value - invested + income

        series = state.value_series(
            api, ccy=ccy, to=as_of, asset_class=cfg.asset_class, kind=cfg.kind
        )
        if series.empty:
            spark: list[float] = []
        else:
            folded = series.groupby("date", as_index=False, sort=True)["value"].sum()
            spark = [float(item) for item in folded["value"].tail(SPARK_DAYS)]

        class_returns = state.returns(
            api,
            interval=Interval.ALL,
            as_of=as_of,
            ccy=ccy,
            asset_class=cfg.asset_class,
            kind=cfg.kind,
        )

        rows.append(
            tables.SummaryRow(
                key=cfg.key,
                label=cfg.label,
                value=value,
                invested=invested,
                pnl=pnl,
                # a fraction, like core's pnl_pct; summary_view does the x100.
                pnl_pct=(pnl / invested) if invested else None,
                income=income,
                weight=(value / total) if total else 0.0,
                spark=spark,
                return_pct=class_returns.dietz_pct,
                xirr_pct=class_returns.xirr_annualized_pct,
            )
        )
    return rows


def _labelled_growth(api: ReadApi, *, ccy: str, as_of: date) -> pd.DataFrame:
    """Per-class growth lines plus the portfolio total, each labelled for the legend.

    The spec calls for "one growth-of-1 (base 100) line per asset class ...
    plus the portfolio total" -- ``by="asset_class"`` alone never drew that
    total line, and its ``key`` column held the raw class name (``"etf"``)
    rather than the label (``"ETFs"``) the summary table already shows.
    """
    by_class = state.growth_series(api, ccy=ccy, to=as_of, by="asset_class")
    total = state.growth_series(api, ccy=ccy, to=as_of, by="total")
    combined = pd.concat([by_class, total], ignore_index=True)
    if combined.empty:
        return combined
    # setdefault, not a dict comprehension: two CONFIGS rows share
    # asset_class="fund" (Funds vs. Mutual Funds, split only by `kind`, which
    # this class-level grouping cannot see), so the first row's label wins
    # rather than whichever happens to iterate last.
    labels: dict[str, str] = {}
    for cfg in CONFIGS:
        labels.setdefault(cfg.asset_class, cfg.label)
    labels["total"] = "Portfolio"
    combined["key"] = combined["key"].map(lambda key: labels.get(key, key))
    return combined


def _labelled_drawdown(api: ReadApi, *, ccy: str, as_of: date) -> pd.DataFrame:
    by_class = state.drawdown_series(api, ccy=ccy, to=as_of, by="asset_class")
    total = state.drawdown_series(api, ccy=ccy, to=as_of, by="total")
    combined = pd.concat([by_class, total], ignore_index=True)
    if combined.empty:
        return combined
    labels: dict[str, str] = {}
    for cfg in CONFIGS:
        labels.setdefault(cfg.asset_class, cfg.label)
    labels["total"] = "Portfolio"
    combined["key"] = combined["key"].map(lambda key: labels.get(key, key))
    return combined


def _labelled_xirr_trend(api: ReadApi, *, ccy: str, as_of: date) -> pd.DataFrame:
    by_class = state.xirr_trend(api, ccy=ccy, to=as_of, by="asset_class")
    total = state.xirr_trend(api, ccy=ccy, to=as_of, by="total")
    combined = pd.concat([by_class, total], ignore_index=True)
    if combined.empty:
        return combined
    labels: dict[str, str] = {}
    for cfg in CONFIGS:
        labels.setdefault(cfg.asset_class, cfg.label)
    labels["total"] = "Portfolio"
    combined["key"] = combined["key"].map(lambda key: labels.get(key, key))
    return combined


def allocation_frame(rows: Sequence[tables.SummaryRow]) -> pd.DataFrame:
    positive = [row for row in rows if row.value > 0]
    return pd.DataFrame(
        {
            "label": [row.label for row in positive],
            "value": [row.value for row in positive],
        }
    )


def render_dashboard(api: ReadApi, *, today: date | None = None) -> None:
    theme.install()
    as_of = today or state.today()
    ccy = state.display_ccy()

    st.title("Portfolio")
    sync_status.badge(api)
    sync_status.stale_warning(api, today=as_of)
    interval = intervals.interval_control()

    try:
        positions = state.positions(api, as_of=as_of, ccy=ccy)
        series = state.value_series(api, ccy=ccy, to=as_of)
        delta = (
            api.interval_delta(series, interval=interval, as_of=as_of)
            if not series.empty
            else None
        )
        portfolio_returns = state.returns(api, interval=interval, as_of=as_of, ccy=ccy)
    except MissingFx as e:
        sync_status.missing_fx(e)
        return
    sync_status.outdated_warning(api, positions, as_of=as_of)
    value = float(positions["value"].sum()) if not positions.empty else 0.0
    invested = float(positions["net_invested"].sum()) if not positions.empty else 0.0
    income = float(positions["income"].sum()) if not positions.empty else 0.0
    cards.metric_row(
        cards.headline_cards(
            ccy=ccy,
            interval_label=interval.value,
            value=value,
            invested=invested,
            pnl=value - invested + income,
            income=income,
            income_label="Income",
            delta=delta,
            returns=portfolio_returns,
        )
    )

    if positions.empty:
        st.info("No holdings yet. Import a statement or add a record.")

    charts.show(
        charts.value_pl_chart(series, ccy=ccy, title="Portfolio value and P/L"),
        key="dashboard_value_pl",
    )

    if not series.empty and bool(series["is_snapshot"].any()):
        st.caption(
            "Some Ann. (TWR)/drawdown figures on this page exclude "
            "snapshot-valued holdings (no daily price to trend)."
        )

    growth = _labelled_growth(api, ccy=ccy, as_of=as_of)
    charts.show(
        charts.growth_chart(growth, title="Growth of 100 by asset class and total"),
        key="dashboard_growth",
    )

    xirr_trend = _labelled_xirr_trend(api, ccy=ccy, as_of=as_of)
    xirr_trend_display = xirr_trend.assign(xirr_pct=xirr_trend["xirr_pct"] * 100.0)
    charts.show(
        charts.xirr_trend_chart(
            xirr_trend_display, title="XIRR (annualized) by asset class and total"
        ),
        key="dashboard_xirr_trend",
    )

    drawdown = _labelled_drawdown(api, ccy=ccy, as_of=as_of)
    drawdown_display = drawdown.assign(drawdown_pct=drawdown["drawdown_pct"] * 100.0)
    charts.show(
        charts.drawdown_chart(
            drawdown_display, title="Drawdown by asset class and total"
        ),
        key="dashboard_drawdown",
    )

    monthly = monthly_returns(series).assign(
        return_pct=lambda d: d["return_pct"] * 100.0
    )
    charts.show(
        charts.bar_monthly(
            monthly,
            x="date",
            y="return_pct",
            title="Portfolio monthly return",
            y_title="Return (%)",
        ),
        key="dashboard_monthly_return",
    )

    rows = summary_rows(api, ccy=ccy, as_of=as_of)
    left, right = st.columns([1, 2])
    with left:
        charts.show(
            charts.donut(
                allocation_frame(rows),
                names="label",
                values="value",
                title="Allocation",
            ),
            key="dashboard_allocation",
        )
    with right:
        selected = tables.summary_table(rows, ccy=ccy, key="dashboard_summary")

    _render_page_links()

    if selected is not None:
        _switch_to(selected)


def _pages() -> dict[str, str | Path]:
    registry = st.session_state.get(state.PAGES_KEY)
    return dict(registry) if isinstance(registry, dict) else {}


def _render_page_links() -> None:
    pages = _pages()
    if not pages:
        return
    for column, cfg in zip(st.columns(len(CONFIGS)), CONFIGS, strict=False):
        page = pages.get(cfg.slug)
        if page is None:
            continue
        with column:
            st.page_link(page, label=cfg.label, icon=cfg.icon)


def _switch_to(key: str) -> None:
    pages = _pages()
    slug = next((cfg.slug for cfg in CONFIGS if cfg.key == key), None)
    page = pages.get(slug) if slug else None
    if page is not None:
        st.switch_page(page)
