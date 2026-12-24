"""Bond-specific sections: interest over time, the schedule, per-bond history."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from yap.ui import format as fmt
from yap.ui import state
from yap.ui.components import charts

if TYPE_CHECKING:
    from yap.ui.classes import PageContext

SCHEDULE_COLUMNS = [
    "Bond",
    "Invested",
    "Interest",
    "Rate %",
    "Due",
    "Days left",
    "Status",
]


def interest_panel(ctx: PageContext) -> None:
    st.subheader("Interest received")
    # core.read_api.income_series returns date, key, income -- already monthly
    # (freq="M") and already in the display currency.
    income = state.income_series(ctx.api, ccy=ctx.ccy, asset_class="bond")
    if income.empty:
        monthly = pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "income": pd.Series(dtype="float64"),
            }
        )
    else:
        monthly = income.groupby("date", as_index=False, sort=True).agg(
            income=("income", "sum")
        )
    charts.show(
        charts.bar_monthly(
            monthly,
            x="date",
            y="income",
            title="Monthly interest",
            y_title=f"Interest ({ctx.ccy})",
        ),
        key="bond_interest_monthly",
    )


def schedule_view(
    assets: pd.DataFrame, positions: pd.DataFrame, *, today: date
) -> pd.DataFrame:
    if assets.empty or positions.empty:
        return pd.DataFrame(
            {name: pd.Series(dtype="object") for name in SCHEDULE_COLUMNS}
        )

    merged = positions.merge(
        assets[["id", "attrs"]], left_on="asset_id", right_on="id", how="left"
    )
    attrs = merged["attrs"].apply(lambda value: dict(value or {}))
    due = attrs.apply(lambda value: value.get("due_date"))
    days = due.apply(lambda value: fmt.days_to(value, today))
    return pd.DataFrame(
        {
            "Bond": merged["name"],
            "Invested": merged["net_invested"],
            "Interest": merged["income"],
            "Rate %": attrs.apply(lambda value: value.get("interest_rate")),
            "Due": due,
            "Days left": days,
            "Status": days.apply(
                lambda value: "Matured" if value is not None and value < 0 else "Active"
            ),
        },
        columns=SCHEDULE_COLUMNS,
    )


def schedule_panel(ctx: PageContext) -> None:
    st.subheader("Schedule")
    view = schedule_view(
        state.assets(ctx.api, asset_class="bond"), ctx.positions, today=ctx.today
    )
    if view.empty:
        st.info("No bonds to schedule.")
        return
    st.dataframe(
        view,
        key="bond_schedule",
        hide_index=True,
        column_config={
            "Invested": st.column_config.NumberColumn(format=f"{ctx.ccy} %.2f"),
            "Interest": st.column_config.NumberColumn(format=f"{ctx.ccy} %.2f"),
            "Rate %": st.column_config.NumberColumn(format="%.2f %%"),
            "Days left": st.column_config.NumberColumn(format="%d"),
        },
    )


def interest_history_panel(ctx: PageContext, asset_id: int) -> None:
    st.subheader("Interest history")
    tx = state.transactions(ctx.api, asset_class="bond", asset_id=asset_id)
    payments = tx[tx["type"] == "INTEREST"] if not tx.empty else tx
    if payments.empty:
        st.info("No interest payments for this bond yet.")
        return
    # transactions are unconverted, so label the axis with the bond's own currency.
    ccy = fmt.native_ccy(payments, ctx.ccy)
    history = payments.sort_values("date")[["date", "amount"]].copy()
    history["amount"] = history["amount"].cumsum()
    charts.show(
        charts.line(
            history,
            x="date",
            y="amount",
            title="Cumulative interest",
            y_title=f"Interest ({ccy})",
        ),
        key=f"bond_interest_{asset_id}",
    )
