from __future__ import annotations

import pandas as pd
import pytest

from yap.ui import theme
from yap.ui.components import charts
from tests.ui.fakes import AS_OF, FakeReadApi


def series() -> pd.DataFrame:
    return FakeReadApi().value_series(display_ccy="CZK", to=AS_OF)


def test_value_pl_chart_has_four_named_traces() -> None:
    fig = charts.value_pl_chart(series(), ccy="CZK")

    assert [trace.name for trace in fig.data] == ["Invested", "Value", "Profit", "Loss"]
    assert fig.data[0].fillcolor is not None
    assert fig.data[1].line.color == theme.PALETTE[0]
    assert fig.data[2].line.color == theme.POS
    assert fig.data[3].line.color == theme.NEG


def test_value_pl_chart_axes_and_controls() -> None:
    fig = charts.value_pl_chart(series(), ccy="EUR")

    assert fig.layout.yaxis.title.text == "Value (EUR)"
    assert fig.layout.yaxis2.title.text == "P/L (EUR)"
    assert fig.layout.xaxis.rangeselector.buttons is not None
    assert len(fig.layout.shapes) == 1  # the zero rule on the P/L axis
    assert fig.layout.shapes[0].yref == "y2"


def test_value_pl_chart_of_an_empty_series() -> None:
    fig = charts.value_pl_chart(series().iloc[0:0], ccy="CZK")
    assert fig.data == ()


def test_price_with_trades_marks_buys_and_sells() -> None:
    prices = FakeReadApi().price_series(asset_id=1, display_ccy="CZK", to=AS_OF)
    fig = charts.price_with_trades(prices, ccy="CZK", name="VWCE")

    assert [trace.name for trace in fig.data] == ["Price", "Buy", "Sell"]
    assert fig.data[1].marker.symbol == "triangle-up"
    assert fig.data[1].marker.color == theme.POS
    assert fig.data[2].marker.symbol == "triangle-down"
    assert fig.data[2].marker.color == theme.NEG
    assert len(fig.data[1].x) == 1
    assert len(fig.data[2].x) == 1
    assert fig.layout.yaxis.title.text == "Price (CZK)"


def test_markers_sit_on_the_display_price_line_not_the_native_trade_price() -> None:
    prices = FakeReadApi().price_series(asset_id=1, display_ccy="CZK", to=AS_OF)
    fig = charts.price_with_trades(prices, ccy="CZK", name="VWCE")
    marked = prices[prices["buy_quantity"].notna()]

    assert fig.data[1].y[0] == pytest.approx(float(marked["price"].iloc[0]))
    assert fig.data[1].customdata[0][1] == pytest.approx(
        float(marked["buy_price"].iloc[0])
    )


def test_price_with_trades_without_prices() -> None:
    empty = FakeReadApi(empty=True).price_series(
        asset_id=1, display_ccy="CZK", to=AS_OF
    )
    assert charts.price_with_trades(empty, ccy="CZK", name="VWCE").data == ()
