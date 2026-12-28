from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from yap.core import auth
from yap.ui import guard

APP = Path(__file__).resolve().parents[2] / "yap" / "app.py"


@pytest.fixture(autouse=True)
def own_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(auth, "_N", 2**4)
    monkeypatch.setattr(guard, "_sessions", {})


def status(method: str, path: str) -> int:
    """What the guard answers; 200 means the request reached the app behind it."""
    sent: list[Any] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def receive() -> Any:
        return {"type": "http.request"}

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": []}
    asyncio.run(guard.RequestGuard(app)(scope, receive, send))
    return sent[0]["status"]


def upload(session: str, prefix: str = "") -> int:
    return status("PUT", f"{prefix}/_stcore/upload_file/{session}/file")


def test_without_a_login_uploads_pass_through() -> None:
    assert upload("anyone") == 200  # the empty app behind the guard


def test_only_a_logged_in_session_may_upload() -> None:
    auth.store("correct horse battery")
    current = auth.check_usable()
    assert current is not None

    assert upload("mine") == 403
    guard.allow("mine", current)
    assert upload("mine") == 200
    assert upload("mine", "/behind/a/proxy") == 200
    assert upload("other") == 403

    auth.store("another secret entirely")
    assert upload("mine") == 403


def test_forgetting_a_session_and_a_damaged_file_refuse() -> None:
    auth.store("correct horse battery")
    guard.allow("mine", auth.check_usable() or "")
    guard.forget("mine")
    assert upload("mine") == 403

    auth.auth_path().write_text("nonsense")
    assert upload("mine") == 403


def test_metrics_are_not_served() -> None:
    assert status("GET", "/_stcore/metrics") == 404


def test_the_entry_point_wraps_the_pages_in_the_guard() -> None:
    text = APP.read_text()
    assert '"main.py",' in text
    assert "middleware=[Middleware(RequestGuard)]" in text
