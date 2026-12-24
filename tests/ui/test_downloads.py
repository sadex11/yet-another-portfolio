"""Sidebar statements: a download button per broker, last time, confirm import."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from yap.ui import downloads
from tests.ui.fakes import FakeReadApi

DOWNLOADED = {
    "source": "broker_x",
    "running": False,
    "last_downloaded_at": "2026-11-10 08:36:00",
    "latest": {
        "id": 7,
        "status": "downloaded",
        "started_at": "2026-11-10 08:30:00",
        "finished_at": "2026-11-10 08:36:00",
        "date_from": "2026-10-10",
        "date_to": "2026-11-10",
        "file_path": "/repo/downloads/broker_x/EUR_52947761.xlsx",
        "preview": {"parsed": 19, "new": 10, "duplicates": 9, "errors": []},
        "error": None,
    },
}


@pytest.fixture(autouse=True)
def _mac_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloads, "_unsupported", lambda: None)


def _app(api) -> None:  # type: ignore[no-untyped-def]
    import streamlit as st

    from yap.ui import downloads

    with st.sidebar:
        downloads.render(api)


def test_local_time_converts_from_utc() -> None:
    assert downloads.local_time(None) is None
    stamp = downloads.local_time("2026-11-10 08:36:00")
    assert stamp is not None and stamp.startswith("10.11.2026")


def test_caption_states() -> None:
    never = {"source": "lender_b", "last_downloaded_at": None, "latest": None}
    assert downloads.caption(never, running=False) == "Last download: never"
    assert downloads.caption(never, running=True) == "Downloading…"

    logged_out = {**never, "latest": {"status": "login_required"}}
    assert "Log in to Lender B in Chrome" in downloads.caption(
        logged_out, running=False
    )

    failed = {**never, "latest": {"status": "failed", "error": "boom"}}
    assert downloads.caption(failed, running=False).endswith("Last try failed: boom")


def test_caption_hints_at_the_accessibility_grant() -> None:
    error = (
        "AccessibilityError: Grant Accessibility to Terminal, then retry "
        "(System Settings > Privacy & Security > Accessibility)"
    )
    status = {"source": "lender_b", "latest": {"status": "failed", "error": error}}

    assert downloads.caption(status, running=False).endswith(
        " · Grant Accessibility to Terminal, then retry"
    )


def test_sidebar_shows_a_button_per_source() -> None:
    at = AppTest.from_function(_app, kwargs={"api": FakeReadApi()}).run()

    assert [b.label for b in at.sidebar.button] == [
        "Broker X",
        "Lender A",
        "Lender B",
        "Fund Shop",
        "Pension Fund",
    ]
    assert [c.value for c in at.sidebar.caption] == ["Last download: never"] * 5


def test_click_spawns_the_download(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[str] = []

    class Proc:
        def poll(self) -> Any:
            return None

    def fake_trigger(source: str) -> Proc:
        started.append(source)
        return Proc()

    monkeypatch.setattr(downloads, "_trigger", fake_trigger)
    at = AppTest.from_function(_app, kwargs={"api": FakeReadApi()}).run()

    at.sidebar.button(key="download_lender_a").click().run()

    assert started == ["lender_a"]
    assert at.sidebar.button(key="download_lender_a").disabled
    assert "Downloading…" in [c.value for c in at.sidebar.caption]


def test_downloaded_run_offers_import() -> None:
    api = FakeReadApi(downloads={"broker_x": DOWNLOADED})
    at = AppTest.from_function(_app, kwargs={"api": api}).run()

    assert at.sidebar.expander[0].label.startswith("Broker X: 10 new of 19")
    at.sidebar.button(key="confirm_broker_x").click().run()

    assert ("confirm_download", {"run_id": 7}) in api.calls


def test_a_running_download_disables_every_button() -> None:
    api = FakeReadApi(
        downloads={"lender_b": {**DOWNLOADED, "source": "lender_b", "running": True}}
    )
    at = AppTest.from_function(_app, kwargs={"api": api}).run()

    # One download at a time: every button waits for the running one.
    assert all(button.disabled for button in at.sidebar.button)
    assert "Downloading…" in [c.value for c in at.sidebar.caption]
    assert len(at.sidebar.expander) == 0


def test_fund_shop_running_caption_asks_for_the_login() -> None:
    status = {"source": "fund_shop"}

    assert "log in to Fund Shop online in Chrome" in downloads.caption(
        status, running=True
    )
    assert downloads.caption({"source": "broker_x"}, running=True) == "Downloading…"


def test_a_disconnected_extension_gets_a_hint() -> None:
    error = "Browser extension not connected (tabs_context_mcp failed twice)"
    status = {"source": "lender_b", "latest": {"status": "failed", "error": error}}

    assert "Claude extension not connected" in downloads.caption(status, running=False)
