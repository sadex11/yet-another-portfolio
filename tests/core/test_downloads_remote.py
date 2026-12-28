"""The browser agent protocol: server handler + RemoteBrowser client over loopback."""

from __future__ import annotations

import base64
import sqlite3
import subprocess
import sys
import threading
from datetime import date
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from yap.core.downloads import remote
from yap.core.downloads.runner import AgentResult

TOKEN = "t" * 20


@pytest.mark.parametrize(
    "module",
    ["yap.core.downloads.runner", "yap.core.downloads.remote"],
)
def test_either_module_imports_first(module: str) -> None:
    # runner and remote import each other; a fresh interpreter catches a
    # module-level use of the other one (here, pytest already loaded both).
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


@pytest.fixture(autouse=True)
def no_network() -> None:
    """Overrides the suite-wide block: these tests talk to 127.0.0.1 only."""


@pytest.fixture
def agent_url():  # type: ignore[no-untyped-def]
    calls: list[tuple[str, date, date]] = []

    def job(source: str, date_from: date, date_to: date) -> dict[str, Any]:
        calls.append((source, date_from, date_to))
        return {
            "status": "ok",
            "message": "done",
            "data": {},
            "files": [
                {"name": "../evil/a.csv", "data": base64.b64encode(b"x,y\n").decode()}
            ],
        }

    server = ThreadingHTTPServer(("127.0.0.1", 0), remote.make_handler(TOKEN, job))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", calls
    server.shutdown()
    server.server_close()


def test_round_trip_stages_the_file_under_a_safe_name(
    agent_url: tuple[str, list], tmp_path: Path
) -> None:
    url, calls = agent_url
    mac = remote.RemoteBrowser(url, TOKEN, staging=tmp_path)

    result = mac.run("lender_b", date(2026, 11, 9), date(2026, 12, 9), 5)

    assert result.status == "ok"
    assert calls == [("lender_b", date(2026, 11, 9), date(2026, 12, 9))]
    assert [p.parent for p in mac.files] == [tmp_path]
    assert mac.files[0].name == "a.csv"
    assert mac.collect(set(), 1) == mac.files


def test_wrong_token_is_rejected(agent_url: tuple[str, list], tmp_path: Path) -> None:
    url, calls = agent_url
    result = remote.RemoteBrowser(url, "wrong", tmp_path).run(
        "lender_b", date(2026, 11, 9), date(2026, 12, 9), 5
    )
    assert result.status == "error" and "401" in result.message
    assert calls == []


def test_unreachable_agent_is_a_clear_error(tmp_path: Path) -> None:
    result = remote.RemoteBrowser("http://127.0.0.1:9", TOKEN, tmp_path).run(
        "broker_x", date(2026, 11, 9), date(2026, 12, 9), 1
    )
    assert result.status == "error" and "unreachable" in result.message


def test_unknown_source_is_a_400(agent_url: tuple[str, list], tmp_path: Path) -> None:
    url, _ = agent_url
    result = remote.RemoteBrowser(url, TOKEN, tmp_path).run(
        "nope", date(2026, 11, 9), date(2026, 12, 9), 1
    )
    assert "400" in result.message


def test_run_job_reports_failures_instead_of_raising() -> None:
    def boom() -> None:
        raise RuntimeError("no accessibility")

    answer = remote.run_job(
        "lender_b", date(2026, 11, 9), date(2026, 12, 9), preflight=boom
    )
    assert answer["status"] == "error" and "no accessibility" in answer["message"]


def test_run_job_returns_the_collected_files(tmp_path: Path) -> None:
    def agent(argv, cwd, timeout):  # type: ignore[no-untyped-def]
        (tmp_path / "lender_b.csv").write_text("a,b\n")
        return AgentResult("ok", "done")

    answer = remote.run_job(
        "lender_b",
        date(2026, 11, 9),
        date(2026, 12, 9),
        agent=agent,
        claude=lambda: "/bin/claude",
        preflight=lambda: None,
        folders=tmp_path,
        watcher=lambda done: None,
        collector=lambda before, count, folder: [tmp_path / "lender_b.csv"],
    )
    assert answer["status"] == "ok"
    assert base64.b64decode(answer["files"][0]["data"]) == b"a,b\n"
    assert not (tmp_path / "lender_b.csv").exists()


def test_run_download_uses_the_agent_and_still_previews_locally(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / "stage"
    staged.mkdir()
    (staged / "f.csv").write_text("not a statement\n")

    class Fake(remote.RemoteBrowser):
        def run(self, source, date_from, date_to, timeout):  # type: ignore[no-untyped-def]
            self.files = [staged / "f.csv"]
            return AgentResult("ok", "done")


def test_exec_transport_pipes_the_job_through_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        seen.update(argv=argv, **kwargs)
        return subprocess.CompletedProcess(
            argv, 0, stdout=b'{"status": "ok", "files": []}', stderr=b""
        )

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    result = remote.RemoteBrowser("exec:ssh laptop", "", tmp_path).run(
        "lender_b", date(2026, 11, 9), date(2026, 12, 9), 5
    )

    assert result.status == "ok"
    assert seen["argv"][:2] == ["ssh", "laptop"] and len(seen["argv"]) == 3
    assert remote.AGENT_TOKEN_FILE in seen["argv"][2]
    assert '"lender_b"' in seen["argv"][2]


def test_exec_transport_timeout_is_capped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        seen["argv"] = argv
        return subprocess.CompletedProcess(
            argv, 0, stdout=b'{"status": "ok", "files": []}', stderr=b""
        )

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    remote.RemoteBrowser("exec:run --timeout {timeout} --", "", tmp_path).run(
        "lender_b", date(2026, 11, 9), date(2026, 12, 9), 15 * 60
    )

    assert seen["argv"][:4] == ["run", "--timeout", "600", "--"]


def test_exec_transport_reports_an_agent_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        remote.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(
            argv, 0, stdout=b'{"error": "bad token"}', stderr=b""
        ),
    )
    result = remote.RemoteBrowser("exec:ssh laptop", "", tmp_path).run(
        "lender_b", date(2026, 11, 9), date(2026, 12, 9), 5
    )
    assert result.status == "error" and "bad token" in result.message
