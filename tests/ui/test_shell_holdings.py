from __future__ import annotations

from streamlit.testing.v1 import AppTest

from tests.ui.fakes import FakeReadApi


def _app(slug: str, api, select: bool) -> None:
    from datetime import date

    import streamlit as st

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval
    from yap.ui.shell import render_holdings_tab

    cfg = config_by_slug(slug)
    as_of = date(2026, 9, 10)
    if select:
        st.session_state[f"{cfg.key}_positions"] = {
            "selection": {"rows": [0], "columns": []}
        }
    positions = state.positions(
        api, as_of=as_of, ccy="CZK", asset_class=cfg.asset_class, kind=cfg.kind
    )
    render_holdings_tab(
        PageContext(
            cfg=cfg,
            api=api,
            ccy="CZK",
            today=as_of,
            interval=Interval.ALL,
            positions=positions,
        )
    )


def run(slug: str, api: FakeReadApi, select: bool = False) -> AppTest:
    return AppTest.from_function(
        _app, kwargs={"slug": slug, "api": api, "select": select}, default_timeout=60
    ).run()


def test_holdings_shows_only_the_grid_without_a_selection(
    fake_api: FakeReadApi,
) -> None:
    at = run("etf", fake_api)

    assert not at.exception
    assert len(at.dataframe) == 1
    assert at.metric == []
    assert at.caption[0].value == "Select a row to see one holding in detail."


def test_selected_priced_holding_shows_cards_and_two_charts(
    fake_api: FakeReadApi,
) -> None:
    at = run("etf", fake_api, select=True)

    assert not at.exception
    assert [m.label for m in at.metric] == [
        "Value",
        "Quantity",
        "Price",
        "P/L",
        "P/L %",
        "Class XIRR",
        "Yield on cost",
    ]
    assert len(at.get("plotly_chart")) == 2  # price with trades + per-asset value/P-L


def test_selected_unpriced_holding_skips_the_price_chart(fake_api: FakeReadApi) -> None:
    at = run("bonds", fake_api, select=True)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2  # per-asset value/P/L + interest history
