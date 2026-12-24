from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from yap.ui.components import tables
from tests.ui.fakes import AS_OF, FakeReadApi


def test_positions_view_columns_and_percent_scaling() -> None:
    positions = FakeReadApi().positions(as_of=AS_OF, display_ccy="CZK")
    view = tables.positions_view(positions, identifier_label="Ticker")

    assert list(view.columns) == [
        "asset_id",
        "Ticker",
        "Name",
        "Quantity",
        "Price",
        "Value",
        "Invested",
        "Income",
        "P/L",
        "P/L %",
        "Weight %",
    ]
    assert view["Weight %"].sum() == pytest.approx(100.0)


def test_positions_view_scales_the_core_pnl_fraction() -> None:
    positions = FakeReadApi().positions(as_of=AS_OF, display_ccy="CZK")
    view = tables.positions_view(positions, identifier_label="Ticker")
    source = positions.set_index("identifier").loc[view["Ticker"].iloc[0]]

    assert view["P/L %"].iloc[0] == pytest.approx(source["pnl_pct"] * 100.0)


def test_transactions_view_sorts_newest_first_and_keeps_p2p_columns() -> None:
    tx = FakeReadApi().transactions(asset_class="p2p")
    view = tables.transactions_view(tx)

    assert list(view.columns) == [
        "Date",
        "Asset",
        "Type",
        "Quantity",
        "Price",
        "Amount",
        "Currency",
        "Loan",
        "Country",
        "Status",
    ]
    assert view["Date"].is_monotonic_decreasing


def test_transactions_view_drops_p2p_columns_when_all_empty() -> None:
    tx = FakeReadApi().transactions(asset_class="etf")
    view = tables.transactions_view(tx)

    assert "Loan" not in view.columns
    assert "Country" not in view.columns


def test_summary_view() -> None:
    # pnl_pct is a fraction on the dataclass, a percentage in the view.
    rows = [
        tables.SummaryRow(
            "etf",
            "ETFs",
            100.0,
            90.0,
            10.0,
            0.111,
            0.0,
            0.6,
            [1.0, 2.0],
            return_pct=None,
            xirr_pct=None,
        ),
        tables.SummaryRow(
            "p2p",
            "P2P",
            50.0,
            50.0,
            5.0,
            0.10,
            5.0,
            0.4,
            [3.0, 4.0],
            return_pct=None,
            xirr_pct=None,
        ),
    ]
    view = tables.summary_view(rows)

    assert list(view.columns) == [
        "key",
        "Class",
        "Trend",
        "Value",
        "Invested",
        "Income",
        "P/L",
        "P/L %",
        "Return % (all)",
        "XIRR",
        "Weight %",
    ]
    assert view["Trend"].iloc[0] == [1.0, 2.0]
    assert view["Weight %"].iloc[1] == pytest.approx(40.0)
    assert view["P/L %"].iloc[0] == pytest.approx(11.1)


def test_summary_view_includes_return_and_xirr_columns() -> None:
    rows = [
        tables.SummaryRow(
            key="etf",
            label="ETFs",
            value=1000.0,
            invested=900.0,
            pnl=100.0,
            pnl_pct=0.111,
            income=0.0,
            weight=1.0,
            spark=[1.0, 2.0],
            return_pct=0.08,
            xirr_pct=0.12,
        )
    ]
    view = tables.summary_view(rows)

    assert "Return % (all)" in view.columns
    assert "XIRR" in view.columns
    assert view.loc[0, "Return % (all)"] == pytest.approx(8.0)
    assert view.loc[0, "XIRR"] == pytest.approx(12.0)


def test_summary_view_handles_none_return_and_xirr() -> None:
    rows = [
        tables.SummaryRow(
            key="etf",
            label="ETFs",
            value=1000.0,
            invested=900.0,
            pnl=100.0,
            pnl_pct=0.111,
            income=0.0,
            weight=1.0,
            spark=[1.0, 2.0],
            return_pct=None,
            xirr_pct=None,
        )
    ]
    view = tables.summary_view(rows)

    assert view.loc[0, "Return % (all)"] is None
    assert view.loc[0, "XIRR"] is None


def test_summary_view_columns_on_an_empty_row_list_still_include_the_new_ones() -> None:
    view = tables.summary_view([])
    assert "Return % (all)" in view.columns
    assert "XIRR" in view.columns


def test_to_csv_round_trips() -> None:
    frame = pd.DataFrame({"a": [1, 2]})
    assert tables.to_csv(frame).startswith(b"a\r\n1")


def _app(api) -> None:
    from datetime import date

    from yap.ui.components import tables

    positions = api.positions(as_of=date(2026, 9, 10), display_ccy="CZK")
    tables.positions_table(positions, ccy="CZK", identifier_label="Ticker", key="pos")
    tables.transactions_table(api.transactions(asset_class="etf"), ccy="CZK", key="tx")
    tables.summary_table(
        [
            tables.SummaryRow(
                "etf",
                "ETFs",
                1.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                [1.0, 2.0],
                return_pct=None,
                xirr_pct=None,
            )
        ],
        ccy="CZK",
        key="sum",
    )


def test_tables_render(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=30).run()

    assert not at.exception
    assert len(at.dataframe) == 3
    assert len(at.dataframe[0].value) == 9
