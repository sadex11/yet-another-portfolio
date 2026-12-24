from __future__ import annotations

from streamlit.testing.v1 import AppTest

from yap.ui.panels import stocks
from tests.ui.fakes import FakeReadApi


def test_dividends_by_stock_sums_dividend_rows() -> None:
    view = stocks.dividends_by_stock(FakeReadApi().transactions(asset_class="stock"))

    assert list(view.columns) == ["key", "amount"]
    assert list(view["key"]) == ["MSFT"]
    assert view["amount"].iloc[0] > 0


def test_dividends_by_stock_without_dividends() -> None:
    view = stocks.dividends_by_stock(FakeReadApi().transactions(asset_class="etf"))
    assert view.empty


def _app(api) -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval
    from yap.ui.panels import stocks

    as_of = date(2026, 9, 10)
    ctx = PageContext(
        cfg=config_by_slug("stocks"),
        api=api,
        ccy="CZK",
        today=as_of,
        interval=Interval.ALL,
        positions=state.positions(api, as_of=as_of, ccy="CZK", asset_class="stock"),
    )
    stocks.dividends_panel(ctx)
    stocks.dividends_for_holding(ctx, 3)


def test_stock_panels_render(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=60).run()

    assert not at.exception
    assert [item.value for item in at.subheader] == [
        "Dividends",
        "Dividends for this stock",
    ]
    assert len(at.get("plotly_chart")) == 3


def test_stock_config_wires_the_panels() -> None:
    from yap.ui.classes import config_by_slug

    cfg = config_by_slug("stocks")
    assert cfg.extra_panels == (stocks.dividends_panel,)
    assert cfg.holding_panels == (stocks.dividends_for_holding,)
