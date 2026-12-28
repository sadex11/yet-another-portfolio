from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.ui.fakes import FakeReadApi
from yap.core import auth
from yap.ui import api as api_module

APP = str(Path(__file__).resolve().parents[2] / "yap" / "main.py")
SECRET = "correct horse battery"


@pytest.fixture
def locked_app(
    fake_api: FakeReadApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AppTest:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(auth, "_N", 2**4)
    monkeypatch.setattr(auth, "FAILURE_DELAY_SECONDS", 0)
    monkeypatch.setattr(api_module, "default_api", lambda: fake_api)
    auth.store(SECRET)
    return AppTest.from_file(APP, default_timeout=90)


def log_in(at: AppTest, secret: str) -> AppTest:
    at.text_input[0].input(secret)
    return at.button[0].click().run()


def assert_locked(at: AppTest) -> None:
    assert not at.exception
    assert not at.metric
    assert not at.sidebar.button
    assert [widget.label for widget in at.text_input] == ["Password or token"]


def test_nothing_is_shown_before_the_login(locked_app: AppTest) -> None:
    assert_locked(locked_app.run())


def test_a_wrong_secret_stays_out(locked_app: AppTest) -> None:
    at = log_in(locked_app.run(), "not the secret")

    assert_locked(at)
    assert at.error[0].value == "Wrong password or token."


def test_the_secret_opens_the_app_and_log_out_closes_it(locked_app: AppTest) -> None:
    at = log_in(locked_app.run(), SECRET)
    assert at.title[0].value == "Portfolio"

    at = next(b for b in at.sidebar.button if b.label == "Log out").click().run()
    assert_locked(at)


def test_a_changed_secret_ends_the_session(locked_app: AppTest) -> None:
    at = log_in(locked_app.run(), SECRET)

    auth.store("another secret entirely")

    assert_locked(at.run())


def test_a_damaged_file_shows_an_error_and_nothing_else(locked_app: AppTest) -> None:
    auth.auth_path().write_text("nonsense")

    at = locked_app.run()

    assert not at.exception
    assert not at.metric
    assert not at.text_input
    assert "damaged" in at.error[0].value
