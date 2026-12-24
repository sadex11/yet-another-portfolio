from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from tests.ui.fakes import FakeReadApi


def _app(api) -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval
    from yap.ui.panels import p2p

    as_of = date(2026, 9, 10)
    p2p.overview_panel(
        PageContext(
            cfg=config_by_slug("p2p"),
            api=api,
            ccy="CZK",
            today=as_of,
            interval=Interval.ALL,
            positions=state.positions(api, as_of=as_of, ccy="CZK", asset_class="p2p"),
        )
    )


def test_p2p_panel_renders_metrics_and_five_charts(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=60).run()

    assert not at.exception
    assert [m.label for m in at.metric] == ["Idle cash", "Active loans"]
    assert len(at.get("plotly_chart")) == 5
    assert [item.value for item in at.subheader] == [
        "Outstanding principal",
        "Monthly earnings",
        "Breakdown",
    ]


def test_the_panel_labels_the_platform_currency(fake_api: FakeReadApi) -> None:
    """read_api.transactions is unconverted; Lender A rows are EUR."""
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=60).run()

    assert at.metric[0].value.startswith("EUR ")
    assert at.caption[0].value == "Amounts in EUR, the platform's own currency."


def test_the_metrics_see_the_loan_fields_through_extra(fake_api: FakeReadApi) -> None:
    """core.metrics.p2p re-parses `extra`; the fake must carry it."""
    from yap.core.metrics import p2p as metrics

    tx = fake_api.transactions(asset_class="p2p")

    assert metrics.active_loans(tx) > 0
    assert not metrics.breakdown(tx, dimension="country").empty
    assert list(metrics.earnings_history(tx).columns) == ["date", "profit_loss"]
    # 5 investments of 50 minus 5 principal repayments of 40.
    assert metrics.outstanding_principal(tx) == pytest.approx(50.0)


def test_p2p_panel_renders_without_data(empty_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _app, kwargs={"api": empty_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert [m.value for m in at.metric] == ["CZK 0.00", "0"]
    assert at.caption == []


def test_p2p_config_wires_the_panel() -> None:
    from yap.ui.classes import config_by_slug
    from yap.ui.panels import p2p

    assert config_by_slug("p2p").extra_panels == (p2p.overview_panel,)
