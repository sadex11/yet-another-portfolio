from __future__ import annotations

from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from yap.core import auth
from yap.ui import guard

APP = Path(__file__).resolve().parents[2] / "yap" / "app.py"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(auth, "_N", 2**4)
    monkeypatch.setattr(guard, "_sessions", {})
    return TestClient(guard.RequestGuard(Starlette()))


def upload(client: TestClient, session: str, prefix: str = "") -> int:
    return client.put(f"{prefix}/_stcore/upload_file/{session}/file").status_code


def test_without_a_login_uploads_pass_through(client: TestClient) -> None:
    assert upload(client, "anyone") == 404  # the empty app behind the guard


def test_only_a_logged_in_session_may_upload(client: TestClient) -> None:
    auth.store("correct horse battery")
    current = auth.check_usable()
    assert current is not None

    assert upload(client, "mine") == 403
    guard.allow("mine", current)
    assert upload(client, "mine") == 404
    assert upload(client, "mine", "/behind/a/proxy") == 404
    assert upload(client, "other") == 403

    auth.store("another secret entirely")
    assert upload(client, "mine") == 403


def test_forgetting_a_session_and_a_damaged_file_refuse(client: TestClient) -> None:
    auth.store("correct horse battery")
    guard.allow("mine", auth.check_usable() or "")
    guard.forget("mine")
    assert upload(client, "mine") == 403

    auth.auth_path().write_text("nonsense")
    assert upload(client, "mine") == 403


def test_metrics_are_not_served(client: TestClient) -> None:
    assert client.get("/_stcore/metrics").text == "Not found"


def test_the_entry_point_wraps_the_pages_in_the_guard() -> None:
    text = APP.read_text()
    assert '"main.py",' in text
    assert "middleware=[Middleware(RequestGuard)]" in text
