"""Every Plotly figure in the app is built here.

Figure factories are pure: they take frames and return go.Figure, so they are
unit-tested without Streamlit. show() is the only function that touches st.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]
import streamlit as st

from yap.ui import theme


def show(fig: go.Figure, *, key: str) -> None:
    """Render a figure. theme=None keeps Streamlit from restyling our template."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def _base(title: str, y_title: str | None = None) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=theme.FULL_TEMPLATE, title=title, hovermode="x unified")
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template=theme.FULL_TEMPLATE,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "showarrow": False,
                "font": {"color": theme.MUTED, "size": 14},
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
            }
        ],
        height=220,
    )
    return fig


def line(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    title: str,
    y_title: str,
    colour: str | None = None,
) -> go.Figure:
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    fig = _base(title, y_title)
    fig.add_trace(
        go.Scatter(
            x=df[x],
            y=df[y],
            mode="lines",
            name=title,
            line={"color": colour or theme.PALETTE[0], "width": 2.5},
            hovertemplate="%{y:,.2f}<extra></extra>",
        )
    )
    return fig


def bar_monthly(
    df: pd.DataFrame, *, x: str, y: str, title: str, y_title: str
) -> go.Figure:
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    fig = _base(title, y_title)
    fig.add_trace(
        go.Bar(
            x=df[x],
            y=df[y],
            name=title,
            marker={"color": theme.PALETTE[1]},
            hovertemplate="%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.25)
    return fig


def donut(df: pd.DataFrame, *, names: str, values: str, title: str) -> go.Figure:
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    labels = list(df[names])
    fig = _base(title)
    fig.add_trace(
        go.Pie(
            labels=labels,
            values=list(df[values]),
            hole=0.55,
            marker={"colors": list(theme.PALETTE[: len(labels)])},
            sort=False,
            hovertemplate="%{label}: %{value:,.2f} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(hovermode=False)
    return fig


_RANGE_BUTTONS = [
    {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
    {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
    {"count": 1, "label": "YTD", "step": "year", "stepmode": "todate"},
    {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
    {"step": "all", "label": "ALL"},
]


def value_pl_chart(
    series: pd.DataFrame, *, ccy: str, title: str = "Value and P/L"
) -> go.Figure:
    """Invested area + value line, with profit/loss areas on a second axis."""
    if series.empty:
        return empty_figure("No history to display yet.")

    frame = series.groupby("date", as_index=False, sort=True).sum(numeric_only=True)
    profit = frame["pnl"].clip(lower=0.0)
    loss = frame["pnl"].clip(upper=0.0)

    fig = _base(title, f"Value ({ccy})")
    fig.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["net_invested"],
            name="Invested",
            mode="lines",
            line={"color": theme.MUTED, "width": 1.5},
            fill="tozeroy",
            fillcolor=theme.INVESTED_FILL,
            hovertemplate="%{y:,.2f}<extra>Invested</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["value"],
            name="Value",
            mode="lines",
            line={"color": theme.PALETTE[0], "width": 2.5},
            hovertemplate="%{y:,.2f}<extra>Value</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame["date"],
            y=profit,
            name="Profit",
            mode="lines",
            yaxis="y2",
            line={"color": theme.POS, "width": 1},
            fill="tozeroy",
            fillcolor=theme.POS_FILL,
            hovertemplate="%{y:,.2f}<extra>Profit</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame["date"],
            y=loss,
            name="Loss",
            mode="lines",
            yaxis="y2",
            line={"color": theme.NEG, "width": 1},
            fill="tozeroy",
            fillcolor=theme.NEG_FILL,
            hovertemplate="%{y:,.2f}<extra>Loss</extra>",
        )
    )
    fig.update_layout(
        yaxis2={
            "title": {"text": f"P/L ({ccy})"},
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "zeroline": False,
        },
        xaxis={"rangeselector": {"buttons": _RANGE_BUTTONS}},
    )
    fig.add_hline(y=0, yref="y2", line={"color": theme.GRID, "dash": "dot", "width": 1})
    return fig


def price_with_trades(prices: pd.DataFrame, *, ccy: str, name: str) -> go.Figure:
    """Close price with buy/sell markers taken from the trade columns."""
    if prices.empty:
        return empty_figure(f"No price history for {name}.")

    fig = _base(f"{name} price", f"Price ({ccy})")
    fig.add_trace(
        go.Scatter(
            x=prices["date"],
            y=prices["price"],
            name="Price",
            mode="lines",
            line={"color": theme.PALETTE[1], "width": 2},
            hovertemplate="%{y:,.2f}<extra>Price</extra>",
        )
    )
    # Markers sit on the (display-currency) price line; the native trade price
    # from buy_price/sell_price is hover-only, so the two units never share an axis.
    for prefix, label, symbol, colour in (
        ("buy", "Buy", "triangle-up", theme.POS),
        ("sell", "Sell", "triangle-down", theme.NEG),
    ):
        marks = prices[prices[f"{prefix}_quantity"].notna()]
        fig.add_trace(
            go.Scatter(
                x=marks["date"],
                y=marks["price"],
                name=label,
                mode="markers",
                marker={"symbol": symbol, "size": 12, "color": colour},
                customdata=marks[[f"{prefix}_quantity", f"{prefix}_price"]],
                hovertemplate="%{y:,.2f} (%{customdata[0]:,.4f} @ %{customdata[1]:,.2f})"
                f"<extra>{label}</extra>",
            )
        )
    return fig


def growth_chart(df: pd.DataFrame, *, title: str = "Growth of 100") -> go.Figure:
    """One line per ``key``, each its own chain-linked TWR index (base 100).

    Percent-comparable by construction -- a 5k P2P line and a 500k ETF line
    share one axis meaningfully because both start at the same 100.
    """
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    fig = _base(title, "Index (start = 100)")
    for position, (key, group) in enumerate(df.groupby("key", sort=True)):
        fig.add_trace(
            go.Scatter(
                x=group["date"],
                y=group["index"],
                name=str(key),
                mode="lines",
                line={
                    "color": theme.PALETTE[position % len(theme.PALETTE)],
                    "width": 2,
                },
                hovertemplate="%{y:,.2f}<extra>" + str(key) + "</extra>",
            )
        )
    fig.update_layout(xaxis={"rangeselector": {"buttons": _RANGE_BUTTONS}})
    return fig


def drawdown_chart(df: pd.DataFrame, *, title: str = "Drawdown") -> go.Figure:
    """One filled area per ``key``: running peak-to-trough drop, 0 = at peak.

    ``df`` is [date, key, drawdown_pct] already scaled to percent by the
    caller (matches bar_monthly's convention)."""
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    fig = _base(title, "Drawdown (%)")
    for position, (key, group) in enumerate(df.groupby("key", sort=True)):
        colour = theme.PALETTE[position % len(theme.PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=group["date"],
                y=group["drawdown_pct"],
                name=str(key),
                mode="lines",
                line={"color": colour, "width": 1.5},
                fill="tozeroy",
                fillcolor=theme.NEG_FILL,
                hovertemplate="%{y:,.2f}%<extra>" + str(key) + "</extra>",
            )
        )
    fig.add_hline(y=0, line={"color": theme.GRID, "dash": "dot", "width": 1})
    fig.update_layout(xaxis={"rangeselector": {"buttons": _RANGE_BUTTONS}})
    return fig


def xirr_trend_chart(
    df: pd.DataFrame, *, title: str = "XIRR (annualized)"
) -> go.Figure:
    """One line per key, each an expanding-window XIRR-to-date, in percent."""
    if df.empty:
        return empty_figure(f"No {title.lower()} to display.")
    fig = _base(title, "XIRR (%)")
    for position, (key, group) in enumerate(df.groupby("key", sort=True)):
        fig.add_trace(
            go.Scatter(
                x=group["date"],
                y=group["xirr_pct"],
                name=str(key),
                mode="lines",
                line={
                    "color": theme.PALETTE[position % len(theme.PALETTE)],
                    "width": 2,
                },
                hovertemplate="%{y:,.2f}%<extra>" + str(key) + "</extra>",
            )
        )
    fig.update_layout(xaxis={"rangeselector": {"buttons": _RANGE_BUTTONS}})
    return fig
