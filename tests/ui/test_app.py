from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from yap.ui import api as api_module
from tests.ui.fakes import FakeReadApi

APP = str(Path(__file__).resolve().parents[2] / "yap" / "main.py")


@pytest.fixture
def app_with_fake(fake_api: FakeReadApi, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(api_module, "default_api", lambda: fake_api)
    return AppTest.from_file(APP, default_timeout=90)


def test_app_starts_on_the_dashboard(app_with_fake: AppTest) -> None:
    at = app_with_fake.run()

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


def test_sidebar_has_currency_and_sync(app_with_fake: AppTest) -> None:
    at = app_with_fake.run()

    assert [widget.label for widget in at.sidebar.selectbox] == ["Display currency"]
    assert at.sidebar.selectbox[0].options == ["CZK", "EUR", "USD"]
    assert [button.label for button in at.sidebar.button] == [
        "Sync now",
        "Broker X",
        "Lender A",
        "Lender B",
        "Fund Shop",
        "Pension Fund",
    ]


def test_currency_switch_reruns(app_with_fake: AppTest) -> None:
    at = app_with_fake.run()
    at.sidebar.selectbox[0].set_value("EUR").run()

    assert not at.exception
    assert at.session_state["display_ccy"] == "EUR"
    assert at.metric[0].value.startswith("EUR ")


def test_pages_are_registered_for_the_dashboard_links(app_with_fake: AppTest) -> None:
    at = app_with_fake.run()

    registry = at.session_state["yap_pages"]
    assert sorted(registry) == [
        "bonds",
        "crypto",
        "dashboard",
        "etf",
        "funds",
        "import",
        "mutual_funds",
        "p2p",
        "stocks",
    ]
