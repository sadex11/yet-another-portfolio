from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest

from yap.ui import theme
from yap.ui.components import charts


def sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-06-01", periods=4, freq="MS"),
            "amount": [10.0, 20.0, 15.0, 25.0],
            "country": ["Latvia", "Poland", "Spain", "Latvia"],
        }
    )


def test_empty_figure_has_no_traces_but_an_annotation() -> None:
    fig = charts.empty_figure("No data yet.")
    assert fig.data == ()
    assert fig.layout.annotations[0].text == "No data yet."


def test_line_uses_the_theme_and_titles_the_axis() -> None:
    fig = charts.line(sample(), x="date", y="amount", title="Amount", y_title="CZK")

    assert len(fig.data) == 1
    assert fig.data[0].line.color == theme.PALETTE[0]
    assert fig.layout.title.text == "Amount"
    assert fig.layout.yaxis.title.text == "CZK"
    assert tuple(fig.layout.template.layout.colorway) == theme.PALETTE


def test_line_of_an_empty_frame_falls_back_to_the_empty_figure() -> None:
    fig = charts.line(
        sample().iloc[0:0], x="date", y="amount", title="Amount", y_title="CZK"
    )
    assert fig.data == ()


def test_bar_monthly_is_one_bar_trace() -> None:
    fig = charts.bar_monthly(
        sample(), x="date", y="amount", title="Monthly", y_title="CZK"
    )

    assert len(fig.data) == 1
    assert fig.data[0].type == "bar"
    assert fig.data[0].marker.color == theme.PALETTE[1]


def test_donut_has_a_hole_and_the_palette() -> None:
    fig = charts.donut(sample(), names="country", values="amount", title="By country")

    assert len(fig.data) == 1
    assert fig.data[0].type == "pie"
    assert fig.data[0].hole == 0.55
    assert tuple(fig.data[0].marker.colors) == theme.PALETTE[: len(fig.data[0].labels)]


def _app() -> None:
    import pandas as pd

    from yap.ui import theme
    from yap.ui.components import charts

    theme.install()
    frame = pd.DataFrame(
        {"date": pd.date_range("2026-06-01", periods=3), "amount": [1.0, 2.0, 3.0]}
    )
    charts.show(
        charts.line(frame, x="date", y="amount", title="t", y_title="CZK"), key="chart"
    )


def test_show_renders_a_plotly_chart() -> None:
    at = AppTest.from_function(_app, default_timeout=30).run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
