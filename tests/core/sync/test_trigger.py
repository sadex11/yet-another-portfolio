"""The UI spawns the CLI as a detached child; it never runs sync in-process."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from yap.core.sync.trigger import sync_argv, trigger_background


class FakePopen:
    """Stand-in for :class:`subprocess.Popen` that records its call."""

    instances: list["FakePopen"] = []

    def __init__(self, argv: list[str], **kwargs: Any) -> None:
        self.argv = argv
        self.kwargs = kwargs
        FakePopen.instances.append(self)

    def poll(self) -> int | None:
        return 0


def spawn(jobs: list[str], **kwargs: Any) -> FakePopen:
    """Trigger a sync against :class:`FakePopen` and return that fake."""
    FakePopen.instances.clear()
    handle = trigger_background(jobs, popen=cast(Any, FakePopen), **kwargs)
    assert len(FakePopen.instances) == 1
    fake = FakePopen.instances[0]
    assert handle is fake
    return fake


def test_sync_argv_targets_the_module_entry_point() -> None:
    assert sync_argv(["fx", "prices"]) == [
        sys.executable,
        "-m",
        "yap.core.cli",
        "sync",
        "--jobs",
        "fx,prices",
    ]


def test_sync_argv_accepts_an_explicit_interpreter() -> None:
    assert sync_argv(["all"], python="/venv/bin/python")[0] == "/venv/bin/python"


def test_sync_argv_defaults_to_all() -> None:
    assert sync_argv([])[-1] == "all"
    assert sync_argv(["  ", ""])[-1] == "all"


@pytest.mark.parametrize("name", ["fx prices", "prices;rm -rf /", "--help", "a/b"])
def test_sync_argv_rejects_anything_that_is_not_a_job_name(name: str) -> None:
    """A name is never quoted away by a shell -- so it must be an identifier.

    (A blank name is dropped rather than rejected; see the ``all`` default.)
    """
    with pytest.raises(ValueError):
        sync_argv(["fx", name])


def test_trigger_rejects_a_bad_job_name_before_spawning_anything() -> None:
    FakePopen.instances.clear()
    with pytest.raises(ValueError):
        trigger_background(["fx; touch pwned"], popen=cast(Any, FakePopen))
    assert FakePopen.instances == []


def test_trigger_detaches_the_child_and_discards_its_streams() -> None:
    fake = spawn(["fx", "prices"])

    assert fake.argv == sync_argv(["fx", "prices"])
    assert fake.kwargs["start_new_session"] is True
    assert fake.kwargs["stdout"] is subprocess.DEVNULL
    assert fake.kwargs["stderr"] is subprocess.DEVNULL
    assert fake.kwargs["stdin"] is subprocess.DEVNULL


def test_trigger_never_goes_through_a_shell() -> None:
    fake = spawn(["fx"])

    assert fake.kwargs.get("shell", False) is False
    assert isinstance(fake.argv, list)


def test_trigger_forwards_an_explicit_interpreter() -> None:
    fake = spawn(["fx"], python="/venv/bin/python")

    assert fake.argv[0] == "/venv/bin/python"


def test_trigger_hands_the_child_the_callers_database_and_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The child must sync the DB the caller is looking at, not a default one."""
    db = tmp_path / "yap.db"
    config = tmp_path / "config.toml"
    monkeypatch.setenv("YAP_DB", str(db))
    monkeypatch.setenv("YAP_CONFIG", str(config))

    env = spawn(["fx"]).kwargs["env"]

    assert env["YAP_DB"] == str(db)
    assert env["YAP_CONFIG"] == str(config)
    assert env["PATH"] == os.environ["PATH"]


def test_trigger_copies_the_environment_rather_than_sharing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_DB", "/tmp/before.db")

    env = spawn(["fx"]).kwargs["env"]
    monkeypatch.setenv("YAP_DB", "/tmp/after.db")

    assert env["YAP_DB"] == "/tmp/before.db"


def test_trigger_really_spawns_a_detached_process(tmp_path: Path) -> None:
    """A real ``Popen``, against a stub interpreter -- never a real sync."""
    stub = tmp_path / "stub-python"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

    handle = trigger_background(["fx"], python=str(stub))
    try:
        assert handle.wait(timeout=30) == 0
    finally:
        if handle.poll() is None:  # pragma: no cover - safety net
            handle.kill()


def test_download_argv_runs_the_download_verb() -> None:
    from yap.core.sync.trigger import download_argv

    assert download_argv("lender_b", python="/py") == [
        "/py",
        "-m",
        "yap.core.cli",
        "download",
        "lender_b",
    ]
    with pytest.raises(ValueError):
        download_argv("x; rm -rf /")


def test_trigger_download_is_detached() -> None:
    from yap.core.sync.trigger import trigger_download

    FakePopen.instances.clear()
    handle = trigger_download("broker_x", python="/py", popen=cast(Any, FakePopen))

    fake = FakePopen.instances[0]
    assert handle is fake
    assert fake.argv[-2:] == ["download", "broker_x"]
    assert fake.kwargs["start_new_session"] is True
    assert fake.kwargs["stdout"] is subprocess.DEVNULL
