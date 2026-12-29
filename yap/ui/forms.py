"""Manual entry. Every form is an st.form inside a page's Add / Import tab.

Nothing here lives in the sidebar, and every successful write invalidates the
read cache so the page redraws with the new row.

The api signatures mirror core/read_api.py (core Task 29): writes are keyed by
(asset_class, identifier) rather than asset_id, `tx_type` carries a TxType
name, `amount` is gross and unsigned (core signs it), and `quantity` is signed
here. There is no `fee` parameter -- a fee is its own FEE transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from yap.core import connectors
from yap.ui import format as fmt, state
from yap.ui.api import entry_currencies

if TYPE_CHECKING:
    from yap.ui.classes import AssetClassConfig, PageContext


def identifier_options(positions: pd.DataFrame) -> list[str]:
    if positions.empty:
        return []
    return sorted({str(value) for value in positions["identifier"]})


def _asset_choices(positions: pd.DataFrame) -> dict[str, str]:
    """Human label -> identifier. Core resolves the id; the UI never sees one."""
    if positions.empty:
        return {}
    return {
        f"{row['name']} ({row['identifier']})": str(row["identifier"])
        for _, row in positions.iterrows()
    }


def trade_form(ctx: "PageContext") -> None:
    """Buy or sell for a priced class; the identifier accepts new values."""
    st.subheader("Add a trade")
    with st.form(f"{ctx.cfg.key}_trade_form"):
        identifier = st.selectbox(
            ctx.cfg.identifier_label,
            identifier_options(ctx.positions),
            accept_new_options=True,
            key=f"{ctx.cfg.key}_trade_identifier",
        )
        name = st.text_input("Name", key=f"{ctx.cfg.key}_trade_name")
        when = st.date_input("Date", value=ctx.today, key=f"{ctx.cfg.key}_trade_date")
        side = st.radio(
            "Side", ["BUY", "SELL"], horizontal=True, key=f"{ctx.cfg.key}_trade_side"
        )
        quantity = st.number_input(
            "Quantity", min_value=0.0, step=1.0, key=f"{ctx.cfg.key}_trade_qty"
        )
        price = st.number_input(
            "Price per unit", min_value=0.0, step=1.0, key=f"{ctx.cfg.key}_trade_price"
        )
        currency = st.selectbox(
            "Currency", list(entry_currencies()), key=f"{ctx.cfg.key}_trade_ccy"
        )
        fee = st.number_input(
            "Fee", min_value=0.0, step=1.0, key=f"{ctx.cfg.key}_trade_fee"
        )
        submitted = st.form_submit_button("Add trade")

    if not submitted:
        return
    if not identifier or quantity <= 0 or price <= 0:
        st.error("Identifier, quantity and price are required.")
        return

    # amount is gross and unsigned (core signs it by tx_type); quantity is not.
    signed_quantity = float(quantity) if side == "BUY" else -float(quantity)
    kind_extra = _new_asset_kind_extra(ctx.cfg)
    ctx.api.add_trade(
        asset_class=ctx.cfg.asset_class,
        identifier=str(identifier),
        date=when,
        tx_type=str(side),
        amount=float(quantity) * float(price),
        currency=str(currency),
        quantity=signed_quantity,
        price=float(price),
        name=name or str(identifier),
        asset_extra=kind_extra,
    )
    if fee > 0:
        # core.read_api.add_trade has no fee parameter; a fee is its own row.
        ctx.api.add_trade(
            asset_class=ctx.cfg.asset_class,
            identifier=str(identifier),
            date=when,
            tx_type="FEE",
            amount=float(fee),
            currency=str(currency),
            quantity=None,
            name=name or str(identifier),
            asset_extra=kind_extra,
        )
    state.invalidate()
    st.toast(f"Added {side} {fmt.plain(identifier)}")


def income_form(ctx: PageContext, *, tx_type: str, label: str) -> None:
    """Dividend or interest payment against an existing asset.

    ``tx_type`` is a core TxType name -- "DIVIDEND" or "INTEREST".
    """
    kind = tx_type.lower()
    st.subheader(f"Add {label.lower()}")
    choices = _asset_choices(ctx.positions)
    if not choices:
        st.info(f"Add a {ctx.cfg.label.lower()[:-1]} first to record {label.lower()}.")
        return

    with st.form(f"{ctx.cfg.key}_{kind}_form"):
        asset = st.selectbox("Asset", list(choices), key=f"{ctx.cfg.key}_{kind}_asset")
        when = st.date_input("Date", value=ctx.today, key=f"{ctx.cfg.key}_{kind}_date")
        amount = st.number_input(
            "Amount", min_value=0.0, step=1.0, key=f"{ctx.cfg.key}_{kind}_amount"
        )
        currency = st.selectbox(
            "Currency", list(entry_currencies()), key=f"{ctx.cfg.key}_{kind}_ccy"
        )
        submitted = st.form_submit_button(f"Add {label.lower()}")

    if not submitted:
        return
    if amount <= 0:
        st.error("Amount must be greater than zero.")
        return

    ctx.api.add_income(
        asset_class=ctx.cfg.asset_class,
        identifier=choices[str(asset)],
        date=when,
        tx_type=tx_type,
        amount=float(amount),
        currency=str(currency),
    )
    state.invalidate()
    st.toast(f"Added {label.lower()} for {fmt.plain(asset)}")


def bond_form(ctx: PageContext) -> None:
    st.subheader("Add a bond")
    with st.form("bond_form"):
        name = st.text_input("Bond name", key="bond_name")
        when = st.date_input("Purchase date", value=ctx.today, key="bond_date")
        invested = st.number_input(
            "Invested amount", min_value=0.0, step=1000.0, key="bond_amount"
        )
        rate = st.number_input(
            "Interest rate %", min_value=0.0, step=0.1, key="bond_rate"
        )
        due = st.date_input("Due date", value=ctx.today, key="bond_due")
        currency = st.selectbox("Currency", list(entry_currencies()), key="bond_ccy")
        submitted = st.form_submit_button("Add bond")

    if submitted:
        if not name or invested <= 0:
            st.error("Name and invested amount are required.")
        else:
            ctx.api.add_asset(
                asset_class="bond",
                identifier=name,
                currency=str(currency),
                name=name,
                price_source="none",
                extra={
                    "interest_rate": float(rate),
                    "due_date": due.isoformat(),
                    "status": "active",
                },
            )
            ctx.api.add_trade(
                asset_class="bond",
                identifier=name,
                date=when,
                tx_type="BUY",
                amount=float(invested),
                currency=str(currency),
                quantity=1.0,
                price=float(invested),
                name=name,
            )
            state.invalidate()
            st.toast(f"Added bond {fmt.plain(name)}")

    income_form(ctx, tx_type="INTEREST", label="Interest payment")


def snapshot_form(ctx: PageContext) -> None:
    st.subheader("Add a contribution")
    choices = _asset_choices(ctx.positions)

    with st.form("fund_contribution_form"):
        fund = st.selectbox(
            "Fund",
            list(choices) or [""],
            accept_new_options=True,
            key="fund_contribution_name",
        )
        when = st.date_input("Date", value=ctx.today, key="fund_contribution_date")
        amount = st.number_input(
            "Amount", min_value=0.0, step=100.0, key="fund_contribution_amount"
        )
        currency = st.selectbox(
            "Currency", list(entry_currencies()), key="fund_contribution_ccy"
        )
        submitted = st.form_submit_button("Add contribution")

    if submitted:
        if not fund or amount <= 0:
            st.error("Fund and amount are required.")
        else:
            ctx.api.add_trade(
                asset_class="fund",
                identifier=_identifier(choices, str(fund)),
                date=when,
                tx_type="BUY",
                amount=float(amount),
                currency=str(currency),
                name=str(fund),
                price_source="snapshot",
                asset_extra=_new_asset_kind_extra(ctx.cfg),
            )
            state.invalidate()
            st.toast(f"Added contribution to {fmt.plain(fund)}")

    st.subheader("Add a value snapshot")
    if not choices:
        st.info("Add a contribution first, then record the fund's value.")
        return

    with st.form("fund_value_form"):
        asset = st.selectbox("Fund", list(choices), key="fund_value_name")
        when = st.date_input("Date", value=ctx.today, key="fund_value_date")
        # Starts empty: zero is a real value, for a holding sold in full.
        value = st.number_input(
            "Value", value=None, min_value=0.0, step=100.0, key="fund_value_amount"
        )
        currency = st.selectbox(
            "Currency", list(entry_currencies()), key="fund_value_ccy"
        )
        submitted = st.form_submit_button("Add value")

    if not submitted:
        return
    if value is None:
        st.error("Enter the value; 0 if the holding was sold in full.")
        return

    ctx.api.add_value_snapshot(
        asset_class="fund",
        identifier=choices[str(asset)],
        date=when,
        value=float(value),
        currency=str(currency),
        extra=_new_asset_kind_extra(ctx.cfg),
    )
    state.invalidate()
    st.toast(f"Recorded value for {fmt.plain(asset)}")


def p2p_form(ctx: PageContext) -> None:
    st.subheader("Add a P2P transaction")
    platforms = (
        identifier_options(ctx.positions)
        or [
            item.statement_import.platform
            for item in connectors.importers().values()
            if item.statement_import and "p2p" in item.statement_import.asset_classes
        ]
        or ["My platform"]
    )
    with st.form("p2p_form"):
        platform = st.selectbox(
            "Platform", platforms, accept_new_options=True, key="p2p_platform"
        )
        when = st.date_input("Date", value=ctx.today, key="p2p_date")
        # Platform labels, mapped to a TxType by core.ledger.map_p2p_type.
        raw_type = st.selectbox(
            "Type",
            [
                "INVESTMENT",
                "REPAYMENT_PRINCIPAL",
                "REPAYMENT_INTEREST",
                "DEPOSIT",
                "WITHDRAWAL",
            ],
            key="p2p_type",
        )
        amount = st.number_input(
            "Amount (signed: negative = cash out)", step=1.0, key="p2p_amount"
        )
        currency = st.selectbox("Currency", list(entry_currencies()), key="p2p_ccy")
        loan_id = st.text_input("Loan id", key="p2p_loan")
        country = st.text_input("Country", key="p2p_country")
        loan_status = st.text_input("Loan status", key="p2p_status")
        submitted = st.form_submit_button("Add transaction")

    if not submitted:
        return
    if amount == 0:
        st.error("Amount must not be zero.")
        return

    ctx.api.add_p2p_transaction(
        platform=str(platform),
        date=when,
        raw_type=str(raw_type),
        amount=float(amount),
        currency=str(currency),
        loan_id=loan_id or None,
        country=country or None,
        loan_status=loan_status or None,
    )
    state.invalidate()
    st.toast(f"Added {raw_type} on {fmt.plain(platform)}")


def stock_form(ctx: "PageContext") -> None:
    """Stocks get both a trade form and a dividend form."""
    trade_form(ctx)
    income_form(ctx, tx_type="DIVIDEND", label="Dividend")


def _identifier(choices: dict[str, str], chosen: str) -> str:
    """A selectbox with accept_new_options returns either a label or a new name."""
    return choices.get(chosen, chosen)


def _new_asset_kind_extra(cfg: "AssetClassConfig") -> dict[str, str] | None:
    """``extra`` for a *newly created* asset on this page, or ``None``.

    A page whose config claims no kinds (``kind is None``) tags nothing --
    every asset of that class is already visible everywhere. A page that
    claims kinds tags new assets with its declared ``default_kind`` (never
    left to fall through untagged, which is what made a hand-added fund
    disappear from every page: see AssetClassConfig.default_kind).
    """
    if cfg.kind is None:
        return None
    # AssetClassConfig.__post_init__ guarantees this whenever cfg.kind is set.
    assert cfg.default_kind is not None
    return {"kind": cfg.default_kind}
