from __future__ import annotations

from datetime import date

from streamlit.testing.v1 import AppTest

from yap.ui.panels import bonds
from tests.ui.fakes import AS_OF, FakeReadApi


def test_schedule_view_columns_and_maturity() -> None:
    api = FakeReadApi()
    view = bonds.schedule_view(
        api.assets(asset_class="bond"),
        api.positions(as_of=AS_OF, display_ccy="CZK", asset_class="bond"),
        today=date(2026, 9, 10),
    )

    assert list(view.columns) == [
        "Bond",
        "Invested",
        "Interest",
        "Rate %",
        "Due",
        "Days left",
        "Status",
    ]
    assert view["Days left"].iloc[0] == (date(2029, 3, 31) - date(2026, 9, 10)).days
    assert view["Status"].iloc[0] == "Active"


def test_schedule_view_marks_matured_bonds() -> None:
    api = FakeReadApi()
    view = bonds.schedule_view(
        api.assets(asset_class="bond"),
        api.positions(as_of=AS_OF, display_ccy="CZK", asset_class="bond"),
        today=date(2030, 1, 1),
    )
    assert view["Status"].iloc[0] == "Matured"


def _app(api) -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval
    from yap.ui.panels import bonds

    as_of = date(2026, 9, 10)
    ctx = PageContext(
        cfg=config_by_slug("bonds"),
        api=api,
        ccy="CZK",
        today=as_of,
        interval=Interval.ALL,
        positions=state.positions(api, as_of=as_of, ccy="CZK", asset_class="bond"),
    )
    bonds.interest_panel(ctx)
    bonds.schedule_panel(ctx)
    bonds.interest_history_panel(ctx, 5)


def test_bond_panels_render(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=60).run()

    assert not at.exception
    assert [item.value for item in at.subheader] == [
        "Interest received",
        "Schedule",
        "Interest history",
    ]
    assert len(at.get("plotly_chart")) == 2
    assert len(at.dataframe) == 1


def test_bond_panels_render_without_data(empty_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _app, kwargs={"api": empty_api}, default_timeout=60
    ).run()
    assert not at.exception


def test_bond_config_wires_the_panels() -> None:
    from yap.ui.classes import config_by_slug

    cfg = config_by_slug("bonds")
    assert cfg.extra_panels == (bonds.interest_panel, bonds.schedule_panel)
    assert cfg.holding_panels == (bonds.interest_history_panel,)
