from __future__ import annotations

from datetime import date

import pandas as pd
from streamlit.testing.v1 import AppTest

from yap.ui.shell import filter_transactions
from tests.ui.fakes import FakeReadApi


def test_filter_transactions_by_type_asset_and_date() -> None:
    tx = FakeReadApi().transactions(asset_class="p2p")

    only_investments = filter_transactions(
        tx,
        types=["INVESTMENT"],
        assets=[],
        start=date(2020, 1, 1),
        end=date(2026, 9, 10),
    )
    assert set(only_investments["raw_type"]) == {"INVESTMENT"}

    windowed = filter_transactions(
        tx,
        types=[],
        assets=["Lender A"],
        start=date(2026, 9, 1),
        end=date(2026, 9, 10),
    )
    assert windowed["date"].min() >= pd.Timestamp("2026-09-01")

    nothing = filter_transactions(
        tx, types=[], assets=["Nope"], start=date(2026, 9, 1), end=date(2026, 9, 10)
    )
    assert nothing.empty


def _app(slug: str, api) -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval
    from yap.ui.shell import render_transactions_tab

    cfg = config_by_slug(slug)
    as_of = date(2026, 9, 10)
    positions = state.positions(
        api, as_of=as_of, ccy="CZK", asset_class=cfg.asset_class, kind=cfg.kind
    )
    render_transactions_tab(
        PageContext(
            cfg=cfg,
            api=api,
            ccy="CZK",
            today=as_of,
            interval=Interval.ALL,
            positions=positions,
        )
    )


def test_transactions_tab_has_filters_and_a_download(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _app, kwargs={"slug": "p2p", "api": fake_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert [widget.label for widget in at.multiselect] == ["Type", "Asset"]
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 20
    assert [button.label for button in at.download_button] == ["Download CSV"]


def test_type_filter_narrows_the_table(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _app, kwargs={"slug": "p2p", "api": fake_api}, default_timeout=60
    ).run()
    at.multiselect[0].set_value(["INVESTMENT"]).run()

    assert not at.exception
    assert len(at.dataframe[0].value) == 5


def test_empty_transactions_show_a_hint(empty_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _app, kwargs={"slug": "p2p", "api": empty_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert at.info[0].value == "No transactions yet."
