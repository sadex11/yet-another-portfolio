"""Metric tiles. Card construction is pure; metric_row is the only Streamlit call."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from yap.ui import format as fmt
from yap.ui.api import Delta, Returns


@dataclass(frozen=True)
class Card:
    label: str
    value: str
    delta: str | None = None
    help: str | None = None


def metric_row(cards: Sequence[Card]) -> None:
    for column, card in zip(st.columns(len(cards)), cards, strict=True):
        with column:
            st.metric(
                card.label,
                card.value,
                delta=card.delta,
                help=card.help,
                border=True,
            )


def headline_cards(
    *,
    ccy: str,
    interval_label: str,
    value: float,
    invested: float,
    pnl: float,
    income: float,
    income_label: str | None,
    delta: Delta | None,
    returns: Returns | None = None,
) -> list[Card]:
    """The tiles above the tabs: value, invested, P/L, income (or P/L %),
    plus time-aware return, XIRR and TWR (added; the five above unchanged)."""
    note = f"Change over {interval_label}"
    built = [
        Card(
            "Value",
            fmt.money(value, ccy),
            fmt.delta_money(delta.value_change if delta else None, ccy),
            note,
        ),
        Card(
            "Invested",
            fmt.money(invested, ccy),
            fmt.delta_money(delta.invested_change if delta else None, ccy),
            note,
        ),
        Card(
            "P/L",
            fmt.money(pnl, ccy),
            fmt.delta_money(delta.pnl_change if delta else None, ccy),
            note,
        ),
    ]
    if income_label:
        built.append(Card(income_label, fmt.money(income, ccy)))
    else:
        # A fraction, like core's pnl_pct -- ratio_pct does the x100.
        built.append(Card("P/L %", fmt.ratio_pct(pnl / invested if invested else None)))
    built.append(
        Card(
            "Return %",
            fmt.ratio_pct(returns.dietz_pct if returns else None),
            help=f"Modified Dietz return over {interval_label}",
        )
    )
    built.append(
        Card(
            "Ann. (XIRR)",
            fmt.ratio_pct(returns.xirr_annualized_pct if returns else None),
            help="Money-weighted annual rate, whole history",
        )
    )
    built.append(
        Card(
            "Ann. (TWR)",
            fmt.ratio_pct(returns.twr_annualized_pct if returns else None),
            help="Time-weighted annual rate, whole history",
        )
    )
    return built


def holding_cards(
    row: pd.Series,
    *,
    ccy: str,
    xirr_pct: float | None = None,
    yield_on_cost_pct: float | None = None,
) -> list[Card]:
    """The tiles for the holding selected in the Holdings table: value,
    quantity, price, P/L, P/L % (unchanged), plus XIRR and yield on cost
    (added).

    ``price_native`` and ``price_currency`` are NaN/None for unpriced classes
    and ``pnl_pct`` is a fraction (NaN when nothing was invested); every
    formatter here renders those as "--".
    """
    currency = row["price_currency"]
    return [
        Card("Value", fmt.money(float(row["value"]), ccy)),
        Card("Quantity", fmt.qty(row["quantity"])),
        Card(
            "Price", fmt.money(row["price_native"], str(currency) if currency else ccy)
        ),
        Card("P/L", fmt.money(float(row["pnl"]), ccy)),
        Card("P/L %", fmt.ratio_pct(row["pnl_pct"])),
        # Labelled "Class", not per-asset: xirr_pct is class-level (core's
        # returns() only scopes by asset_class/kind, never a single asset),
        # and the label discloses that scope instead of implying it is
        # specific to the holding currently selected.
        Card("Class XIRR", fmt.ratio_pct(xirr_pct)),
        Card("Yield on cost", fmt.ratio_pct(yield_on_cost_pct)),
    ]
