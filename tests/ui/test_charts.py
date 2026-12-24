"""yap/ui/components/charts.py figure factories -- pure, no Streamlit call."""

from __future__ import annotations

import pandas as pd

from yap.ui.components.charts import (
    drawdown_chart,
    growth_chart,
    xirr_trend_chart,
)


def test_growth_chart_draws_one_line_per_key() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"]
            ),
            "key": ["etf", "etf", "bond", "bond"],
            "index": [100.0, 105.0, 100.0, 99.0],
        }
    )
    fig = growth_chart(df)
    assert len(fig.data) == 2
    names = {trace.name for trace in fig.data}
    assert names == {"etf", "bond"}


def test_growth_chart_on_an_empty_frame_is_the_shared_empty_figure() -> None:
    empty = pd.DataFrame({"date": [], "key": [], "index": []})
    fig = growth_chart(empty)
    assert fig.layout.annotations[0].text.startswith("No")


def test_drawdown_chart_of_empty_frame_shows_empty_figure() -> None:
    fig = drawdown_chart(pd.DataFrame({"date": [], "key": [], "drawdown_pct": []}))
    assert fig.layout.annotations


def test_drawdown_chart_draws_one_trace_per_key() -> None:
    t1 = pd.Timestamp("2026-01-01")
    t2 = pd.Timestamp("2026-01-02")
    df = pd.DataFrame(
        {
            "date": [t1, t2, t1, t2],
            "key": ["a", "a", "b", "b"],
            "drawdown_pct": [0.0, -5.0, 0.0, -2.0],
        }
    )
    fig = drawdown_chart(df)
    assert len(fig.data) == 2


def test_xirr_trend_chart_of_empty_frame_shows_empty_figure() -> None:
    fig = xirr_trend_chart(pd.DataFrame({"date": [], "key": [], "xirr_pct": []}))
    assert fig.layout.annotations


def test_xirr_trend_chart_draws_one_line_per_key() -> None:
    t1 = pd.Timestamp("2026-01-01")
    t2 = pd.Timestamp("2026-01-02")
    df = pd.DataFrame(
        {
            "date": [t1, t2, t1, t2],
            "key": ["a", "a", "b", "b"],
            "xirr_pct": [5.0, 6.0, 3.0, 4.0],
        }
    )
    fig = xirr_trend_chart(df)
    assert len(fig.data) == 2
