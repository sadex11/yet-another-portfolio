"""Dataframe views and the three tables the app renders.

The *_view functions are pure frame reshaping (unit-tested); the *_table
functions add the column configuration and the selection behaviour.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from yap.ui import theme


@dataclass(frozen=True)
class SummaryRow:
    key: str
    label: str
    value: float
    invested: float
    pnl: float
    pnl_pct: float | None
    income: float
    weight: float
    spark: list[float]
    return_pct: float | None
    xirr_pct: float | None


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\r\n").encode("utf-8")


def positions_view(positions: pd.DataFrame, *, identifier_label: str) -> pd.DataFrame:
    columns = [
        "asset_id",
        identifier_label,
        "Name",
        "Quantity",
        "Price",
        "Value",
        "Invested",
        "Income",
        "P/L",
        "P/L %",
        "Weight %",
    ]
    if positions.empty:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})
    view = pd.DataFrame(
        {
            "asset_id": positions["asset_id"],
            identifier_label: positions["identifier"],
            "Name": positions["name"],
            "Quantity": positions["quantity"],
            "Price": positions["price_native"],
            "Value": positions["value"],
            "Invested": positions["net_invested"],
            "Income": positions["income"],
            "P/L": positions["pnl"],
            # core returns pnl_pct as a fraction (metrics/positions.py).
            "P/L %": positions["pnl_pct"] * 100.0,
            "Weight %": positions["weight"] * 100.0,
        }
    )
    return view.sort_values("Value", ascending=False).reset_index(drop=True)


def positions_table(
    positions: pd.DataFrame, *, ccy: str, identifier_label: str, key: str
) -> int | None:
    """Render the holdings grid; return the selected asset_id, if any."""
    view = positions_view(positions, identifier_label=identifier_label)
    event: Any = st.dataframe(
        view,
        key=key,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_order=[name for name in view.columns if name != "asset_id"],
        column_config={
            "Quantity": st.column_config.NumberColumn(format="%.4f"),
            "Price": st.column_config.NumberColumn(format="%.2f"),
            "Value": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "Invested": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "Income": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "P/L": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "P/L %": st.column_config.NumberColumn(format="%.2f %%"),
            "Weight %": st.column_config.ProgressColumn(
                min_value=0.0, max_value=100.0, format="%.1f %%"
            ),
        },
    )
    rows = (
        list(getattr(event, "selection", {}).get("rows", []))
        if event is not None
        else []
    )
    if not rows or view.empty:
        return None
    return int(view.iloc[rows[0]]["asset_id"])


def transactions_view(tx: pd.DataFrame) -> pd.DataFrame:
    base_columns = ["Date", "Asset", "Type", "Quantity", "Price", "Amount", "Currency"]
    p2p_columns = ["Loan", "Country", "Status"]
    if tx.empty:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in base_columns})

    # core.metrics.p2p.expand_extra names the platform's own label `raw_type`.
    kinds = (
        tx["raw_type"].fillna(tx["type"]) if "raw_type" in tx.columns else tx["type"]
    )
    view = pd.DataFrame(
        {
            "Date": pd.to_datetime(tx["date"]),
            "Asset": tx["identifier"],
            "Type": kinds,
            "Quantity": tx["quantity"],
            "Price": tx["price"],
            "Amount": tx["amount"],
            "Currency": tx["currency"],
            "Loan": tx["loan_id"] if "loan_id" in tx.columns else None,
            "Country": tx["country"] if "country" in tx.columns else None,
            "Status": tx["loan_status"] if "loan_status" in tx.columns else None,
        }
    )
    keep = base_columns + [name for name in p2p_columns if view[name].notna().any()]
    return view[keep].sort_values("Date", ascending=False).reset_index(drop=True)


def transactions_table(tx: pd.DataFrame, *, ccy: str, key: str) -> None:
    view = transactions_view(tx)
    st.dataframe(
        view,
        key=key,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Quantity": st.column_config.NumberColumn(format="%.4f"),
            "Price": st.column_config.NumberColumn(format="%.4f"),
            "Amount": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def summary_view(rows: Sequence[SummaryRow]) -> pd.DataFrame:
    columns = [
        "key",
        "Class",
        "Trend",
        "Value",
        "Invested",
        "Income",
        "P/L",
        "P/L %",
        "Return % (all)",
        "XIRR",
        "Weight %",
    ]
    if not rows:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})
    return pd.DataFrame(
        [
            {
                "key": row.key,
                "Class": row.label,
                "Trend": row.spark,
                "Value": row.value,
                "Invested": row.invested,
                "Income": row.income,
                "P/L": row.pnl,
                "P/L %": None if row.pnl_pct is None else row.pnl_pct * 100.0,
                "Return % (all)": (
                    None if row.return_pct is None else row.return_pct * 100.0
                ),
                "XIRR": None if row.xirr_pct is None else row.xirr_pct * 100.0,
                "Weight %": row.weight * 100.0,
            }
            for row in rows
        ],
        columns=columns,
    )


def summary_table(rows: Sequence[SummaryRow], *, ccy: str, key: str) -> str | None:
    """Per-class summary with a 90-day sparkline; returns the selected class key."""
    view = summary_view(rows)
    event: Any = st.dataframe(
        view,
        key=key,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_order=[name for name in view.columns if name != "key"],
        column_config={
            "Trend": st.column_config.LineChartColumn(
                "90 days", color=theme.PALETTE[0]
            ),
            "Value": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "Invested": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "Income": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "P/L": st.column_config.NumberColumn(format=f"{ccy} %.2f"),
            "P/L %": st.column_config.NumberColumn(format="%.2f %%"),
            "Return % (all)": st.column_config.NumberColumn(format="%.2f %%"),
            "XIRR": st.column_config.NumberColumn(format="%.2f %%"),
            "Weight %": st.column_config.ProgressColumn(
                min_value=0.0, max_value=100.0, format="%.1f %%"
            ),
        },
    )
    selected = (
        list(getattr(event, "selection", {}).get("rows", []))
        if event is not None
        else []
    )
    if not selected or view.empty:
        return None
    return str(view.iloc[selected[0]]["key"])
