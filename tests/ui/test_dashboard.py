from __future__ import annotations

from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from yap.ui.dashboard import allocation_frame, summary_rows
from tests.ui.fakes import FakeReadApi


def test_summary_rows_one_per_config(fake_api: FakeReadApi) -> None:
    rows = summary_rows(fake_api, ccy="CZK", as_of=date(2026, 9, 10))

    assert [row.key for row in rows] == [
        "etf",
        "stock",
        "crypto",
        "bond",
        "fund",
        "mutual_fund",
        "p2p",
    ]
    assert sum(row.weight for row in rows) == pytest.approx(1.0)
    assert all(len(row.spark) > 0 for row in rows)
    assert len(rows[0].spark) <= 90
    # fractions, not percentages -- summary_view does the x100.
    assert rows[0].pnl_pct == pytest.approx(rows[0].pnl / rows[0].invested)


def test_summary_rows_when_empty(empty_api: FakeReadApi) -> None:
    rows = summary_rows(empty_api, ccy="CZK", as_of=date(2026, 9, 10))

    assert len(rows) == 7
    assert all(row.value == 0.0 and row.spark == [] for row in rows)


def test_summary_rows_funds_row_is_unaffected_by_the_mixed_kind_split(
    fake_api: FakeReadApi,
) -> None:
    """The Funds page now mixes a priced ("qualified") and a snapshot-priced
    ("pension") fund, which makes value_series()/returns() split internally --
    but summary_rows() never reads twr_annualized_pct/max_drawdown_pct, and
    its series fold sums across whatever keys value_series() returns, so the
    Funds row must still come out as exactly one SummaryRow."""
    rows = summary_rows(fake_api, ccy="CZK", as_of=date(2026, 9, 10))

    fund_rows = [row for row in rows if row.key == "fund"]
    assert len(fund_rows) == 1
    assert fund_rows[0].value > 0.0
    assert len(fund_rows[0].spark) > 0


def test_allocation_frame_drops_empty_classes(fake_api: FakeReadApi) -> None:
    frame = allocation_frame(summary_rows(fake_api, ccy="CZK", as_of=date(2026, 9, 10)))

    assert list(frame.columns) == ["label", "value"]
    assert (frame["value"] > 0).all()


def _app(api) -> None:
    from datetime import date

    from yap.ui.dashboard import render_dashboard

    render_dashboard(api, today=date(2026, 9, 10))


def run(api: FakeReadApi) -> AppTest:
    return AppTest.from_function(_app, kwargs={"api": api}, default_timeout=60).run()


def test_dashboard_shows_a_snapshot_caption_when_the_whole_portfolio_has_one(
    fake_api: FakeReadApi,
) -> None:
    """I-3 fix: the whole-portfolio ("total") series always includes the
    fake ledger's DPS snapshot fund, so ``is_snapshot`` is true for it even
    though most of the portfolio is normally priced -- the dashboard must
    say so, generically (no per-class split needed at this level)."""
    at = run(fake_api)

    assert not at.exception
    assert any(
        "snapshot" in c.value.lower() and "exclude" in c.value.lower()
        for c in at.caption
    )


def test_dashboard_shows_no_snapshot_caption_when_nothing_is_snapshot_valued(
    empty_api: FakeReadApi,
) -> None:
    at = run(empty_api)

    assert not at.exception
    assert not any("snapshot" in c.value.lower() for c in at.caption)


def test_dashboard_renders(fake_api: FakeReadApi) -> None:
    at = run(fake_api)

    assert not at.exception
    assert at.title[0].value == "Portfolio"
    assert [m.label for m in at.metric] == [
        "Value",
        "Invested",
        "P/L",
        "Income",
        "Return %",
        "Ann. (XIRR)",
        "Ann. (TWR)",
    ]
    # value/P-L + growth-of-100 + xirr trend + drawdown + monthly return + allocation donut
    charts = at.get("plotly_chart")
    assert len(charts) == 6
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 7
    chart_keys = {c.key for c in charts}
    assert {
        "dashboard_xirr_trend",
        "dashboard_drawdown",
        "dashboard_monthly_return",
    } <= chart_keys


def test_dashboard_renders_empty(empty_api: FakeReadApi) -> None:
    at = run(empty_api)

    assert not at.exception
    money_values = [
        m.value for m in at.metric if m.label in {"Value", "Invested", "P/L", "Income"}
    ]
    assert money_values == [
        "CZK 0.00",
        "CZK 0.00",
        "CZK 0.00",
        "CZK 0.00",
    ]
    assert at.info[0].value == "No holdings yet. Import a statement or add a record."


def test_missing_fx_is_shown_not_crashes_on_the_dashboard(fake_api: FakeReadApi) -> None:
    from yap.core.metrics.fx_matrix import MissingFx

    fake_api.raise_missing_fx = MissingFx([("GBP", "2026-09-01")])
    at = run(fake_api)

    assert not at.exception
    assert any("GBP" in el.value for el in at.error)
