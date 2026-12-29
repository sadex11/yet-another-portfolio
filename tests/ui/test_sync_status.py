from __future__ import annotations

from datetime import date
from datetime import datetime

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from yap.ui import sync_status
from tests.ui.fakes import FakeReadApi


def test_status_texts() -> None:
    now = datetime(2026, 9, 10, 20, 30)

    assert sync_status.status(FakeReadApi().last_sync(), now=now, stale=False) == (
        "green",
        "Synced 2h ago",
    )
    assert (
        sync_status.status(FakeReadApi().last_sync(), now=now, stale=True)[0]
        == "orange"
    )
    assert sync_status.status(
        FakeReadApi(failed=True).last_sync(), now=now, stale=False
    ) == ("red", "Sync failed: prices")
    assert sync_status.status(pd.DataFrame(), now=now, stale=False) == (
        "gray",
        "Never synced",
    )


def _badge_app(api) -> None:
    from datetime import datetime

    from yap.ui import sync_status

    sync_status.badge(api, now=datetime(2026, 9, 10, 20, 30))


def test_badge_uses_the_streamlit_badge_directive(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _badge_app, kwargs={"api": fake_api}, default_timeout=30
    ).run()

    assert not at.exception
    assert at.markdown[0].value == ":green-badge[Synced 2h ago]"


def _button_app(api, recorder) -> None:
    from collections.abc import Sequence
    from typing import Any

    from yap.ui import sync_status

    class FakeProcess:
        def poll(self) -> int | None:
            return None

    def fake_trigger(jobs: Sequence[str]) -> Any:
        recorder.append(list(jobs))
        return FakeProcess()

    sync_status._trigger = fake_trigger  # noqa: SLF001
    sync_status.sync_button(api)


def test_sync_button_triggers_all_jobs(fake_api: FakeReadApi) -> None:
    recorder: list[list[str]] = []
    at = AppTest.from_function(
        _button_app, kwargs={"api": fake_api, "recorder": recorder}, default_timeout=30
    ).run()
    at.button[0].click().run()

    assert not at.exception
    assert recorder == [["all"]]
    assert sync_status.RUNNING_KEY in at.session_state


def _stale_app(api, recorder) -> None:
    from collections.abc import Sequence
    from datetime import date
    from typing import Any

    from yap.ui import sync_status

    class FakeProcess:
        def poll(self) -> int | None:
            return None

    def fake_trigger(jobs: Sequence[str]) -> Any:
        recorder.append(list(jobs))
        return FakeProcess()

    sync_status._trigger = fake_trigger  # noqa: SLF001
    sync_status.stale_warning(api, today=date(2026, 9, 10))


def test_stale_warning_offers_a_price_refresh(stale_api: FakeReadApi) -> None:
    recorder: list[list[str]] = []
    at = AppTest.from_function(
        _stale_app, kwargs={"api": stale_api, "recorder": recorder}, default_timeout=30
    ).run()

    assert at.warning[0].value.startswith("Prices are stale")
    at.button[0].click().run()
    # "fx" and "prices" are two of the six names in sync.orchestrator.ALL_JOBS.
    assert recorder == [["fx", "prices"]]


def test_no_warning_when_fresh(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _stale_app, kwargs={"api": fake_api, "recorder": []}, default_timeout=30
    ).run()

    assert at.warning == []
    assert at.button == []


def _outdated_app(api) -> None:
    from datetime import date

    from yap.ui import sync_status

    as_of = date(2026, 9, 10)
    positions = api.positions(as_of=as_of, display_ccy="CZK")
    sync_status.outdated_warning(api, positions, as_of=as_of)


@pytest.mark.parametrize("outdated", [False, True])
def test_a_holding_traded_after_its_value_is_named(
    fake_api: FakeReadApi, monkeypatch: pytest.MonkeyPatch, outdated: bool
) -> None:
    positions = fake_api.positions(as_of=date(2026, 9, 10), display_ccy="CZK")
    first = positions.iloc[0]
    ids = [int(first["asset_id"])] if outdated else []
    monkeypatch.setattr(fake_api, "outdated_values", lambda **_: ids)

    at = AppTest.from_function(
        _outdated_app, kwargs={"api": fake_api}, default_timeout=60
    ).run()

    assert not at.exception
    assert len(at.warning) == int(outdated)
    if outdated:
        assert str(first["identifier"])[:2] in at.warning[0].value


def test_a_name_with_other_punctuation_gets_no_stray_backslash(
    fake_api: FakeReadApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = fake_api.positions

    def positions(**kwargs: object) -> pd.DataFrame:
        frame = real(**kwargs)
        frame.loc[frame.index[0], "identifier"] = "Spoření – *2020*"
        return frame

    monkeypatch.setattr(fake_api, "positions", positions)
    first = int(
        positions(as_of=date(2026, 9, 10), display_ccy="CZK")["asset_id"].iloc[0]
    )
    monkeypatch.setattr(fake_api, "outdated_values", lambda **_: [first])

    at = AppTest.from_function(
        _outdated_app, kwargs={"api": fake_api}, default_timeout=60
    ).run()

    assert r"Spoření – \*2020\*" in at.warning[0].value
