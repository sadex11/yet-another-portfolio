"""Dividend sections for the Stocks page."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from yap.ui import format as fmt
from yap.ui import state
from yap.ui.components import charts

if TYPE_CHECKING:
    from yap.ui.classes import PageContext

_EMPTY = {"key": pd.Series(dtype="object"), "amount": pd.Series(dtype="float64")}


def dividends_by_stock(tx: pd.DataFrame) -> pd.DataFrame:
    if tx.empty:
        return pd.DataFrame(_EMPTY)
    dividends = tx[tx["type"] == "DIVIDEND"]
    if dividends.empty:
        return pd.DataFrame(_EMPTY)
    grouped = dividends.groupby("identifier", as_index=False, sort=True).agg(
        amount=("amount", "sum")
    )
    return grouped.rename(columns={"identifier": "key"})


def dividends_panel(ctx: PageContext) -> None:
    st.subheader("Dividends")
    # income_series is converted (date, key, income); transactions are not.
    income = state.income_series(ctx.api, ccy=ctx.ccy, asset_class="stock")
    if income.empty:
        monthly: pd.DataFrame = pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "income": pd.Series(dtype="float64"),
            }
        )
    else:
        monthly = income.groupby("date", as_index=False, sort=True).agg(
            income=("income", "sum")
        )
    tx = state.transactions(ctx.api, asset_class="stock")
    left, right = st.columns(2)
    with left:
        charts.show(
            charts.bar_monthly(
                monthly,
                x="date",
                y="income",
                title="Monthly dividends",
                y_title=f"Dividends ({ctx.ccy})",
            ),
            key="stock_dividends_monthly",
        )
    with right:
        charts.show(
            charts.donut(
                dividends_by_stock(tx),
                names="key",
                values="amount",
                title=f"By stock ({fmt.native_ccy(tx, ctx.ccy)})",
            ),
            key="stock_dividends_by_stock",
        )


def dividends_for_holding(ctx: PageContext, asset_id: int) -> None:
    st.subheader("Dividends for this stock")
    tx = state.transactions(ctx.api, asset_class="stock", asset_id=asset_id)
    dividends = tx[tx["type"] == "DIVIDEND"] if not tx.empty else tx
    if dividends.empty:
        st.info("No dividends recorded for this stock.")
        return
    charts.show(
        charts.bar_monthly(
            dividends.sort_values("date")[["date", "amount"]],
            x="date",
            y="amount",
            title="Dividend payments",
            y_title=f"Dividends ({fmt.native_ccy(dividends, ctx.ccy)})",
        ),
        key=f"stock_dividends_{asset_id}",
    )
