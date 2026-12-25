from __future__ import annotations

from streamlit.testing.v1 import AppTest

from yap.ui import import_page
from tests.ui.fakes import FakeReadApi


def test_hint_for() -> None:
    assert import_page.hint_for("Auto") is None
    assert import_page.hint_for("Lender A") == "lender_a"
    assert import_page.hint_for("Broker X") == "broker_x"


def test_preview_is_cached_by_content(fake_api: FakeReadApi) -> None:
    first = import_page.preview(fake_api, b"payload", "statement.xlsx", "Lender A")
    second = import_page.preview(fake_api, b"payload", "statement.xlsx", "Lender A")

    assert first.parsed == second.parsed == 2
    assert [call[0] for call in fake_api.calls].count("preview_import") == 1


def test_run_import_calls_the_api_and_invalidates(fake_api: FakeReadApi) -> None:
    report = import_page.run_import(fake_api, b"payload", "statement.xlsx", "Auto")

    assert report.inserted == 1
    assert fake_api.calls[-1] == (
        "import_file",
        {"filename": "statement.xlsx", "hint": None},
    )


def _report_app() -> None:
    from yap.ui import import_page

    class Report:
        detected_format: str | None = "lender_a"
        parsed = 10
        inserted = 7
        skipped = 3
        errors = ["row 4: bad date"]

    import_page.render_report(Report())


def test_render_report() -> None:
    at = AppTest.from_function(_report_app, default_timeout=30).run()

    assert not at.exception
    assert [(m.label, m.value) for m in at.metric] == [
        ("Parsed", "10"),
        ("Inserted", "7"),
        ("Skipped", "3"),
    ]
    assert at.markdown[0].value == ":blue-badge[Detected: lender_a]"
    assert len(at.expander) == 1


def _page_app(api: "FakeReadApi") -> None:
    from datetime import date

    from yap.ui.import_page import render_import_page

    render_import_page(api, today=date(2026, 9, 10))


def test_import_page_renders(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _page_app, kwargs={"api": fake_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert at.title[0].value == "Import"
    assert len(at.get("file_uploader")) == 1
    assert at.selectbox[0].label == "Format"
    assert at.selectbox[0].options == [
        "Auto",
        "Broker X",
        "Lender A",
        "Lender B",
        "Fund Shop",
    ]
    assert [tab.label for tab in at.tabs] == [
        "ETFs",
        "Stocks",
        "Crypto",
        "Bonds",
        "Funds",
        "Mutual Funds",
        "P2P",
    ]


def test_missing_fx_is_shown_not_crashes_on_import(fake_api: FakeReadApi) -> None:
    from yap.core.metrics.fx_matrix import MissingFx

    fake_api.raise_missing_fx = MissingFx([("GBP", "2026-09-01")])
    at = AppTest.from_function(
        _page_app, kwargs={"api": fake_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert len(at.get("file_uploader")) == 1
