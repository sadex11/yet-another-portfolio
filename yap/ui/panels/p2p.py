"""P2P sections. All arithmetic comes from core.metrics.p2p; this is presentation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from yap.core.metrics import p2p as metrics
from yap.ui import format as fmt
from yap.ui import state
from yap.ui.components import cards, charts

if TYPE_CHECKING:
    from yap.ui.classes import PageContext


def overview_panel(ctx: PageContext) -> None:
    tx = state.transactions(ctx.api, asset_class="p2p")
    # read_api.transactions does not convert `amount`; every number below is
    # in the platform's own currency (resolved ambiguity 9).
    ccy = fmt.native_ccy(tx, ctx.ccy)

    cards.metric_row(
        [
            cards.Card("Idle cash", fmt.money(metrics.idle_cash(tx), ccy)),
            cards.Card("Active loans", f"{metrics.active_loans(tx):,}"),
        ]
    )
    if ccy != ctx.ccy:
        st.caption(f"Amounts in {ccy}, the platform's own currency.")

    unknown = metrics.unknown_types(tx)
    if unknown:
        st.warning(
            "Unrecognised transaction types (excluded from principal and earnings): "
            + fmt.plain(", ".join(unknown))
        )

    st.subheader("Outstanding principal")
    charts.show(
        charts.line(
            metrics.outstanding_principal_history(tx),
            x="date",
            y="outstanding",
            title="Outstanding principal",
            y_title=f"Principal ({ccy})",
        ),
        key="p2p_outstanding",
    )
    charts.show(
        charts.line(
            # core names this column profit_loss, not earnings.
            metrics.earnings_history(tx),
            x="date",
            y="profit_loss",
            title="Cumulative earnings",
            y_title=f"Earnings ({ccy})",
        ),
        key="p2p_earnings",
    )

    st.subheader("Monthly earnings")
    charts.show(
        charts.bar_monthly(
            metrics.monthly_earnings(tx),
            x="month",
            y="earnings",
            title="Monthly earnings",
            y_title=f"Earnings ({ccy})",
        ),
        key="p2p_monthly",
    )

    st.subheader("Breakdown")
    left, right = st.columns(2)
    # breakdown() takes the dimension by keyword and names its first column
    # after it -- there is no generic "key" column.
    for column, dimension, title, key in (
        (left, "country", "By country", "p2p_breakdown_country"),
        (right, "loan_status", "By loan status", "p2p_breakdown_status"),
    ):
        with column:
            charts.show(
                charts.donut(
                    metrics.breakdown(tx, dimension=dimension),
                    names=dimension,
                    values="outstanding",
                    title=title,
                ),
                key=key,
            )
