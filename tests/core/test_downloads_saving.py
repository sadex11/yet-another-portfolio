"""Picking up the downloaded file, and never leaving Brave's Save window open."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from yap.core.downloads import saving
from yap.core.downloads.saving import SaveDialog, SaveDialogError


class FakeDialog(SaveDialog):
    """A Save window that, when Save is pressed, finishes ``temp`` as ``final``."""

    def __init__(
        self,
        folder: Path,
        *,
        open_: bool = True,
        works: bool = True,
        fails: bool = False,
    ) -> None:
        self.folder = folder
        self.open = open_
        self.works = works
        self.fails = fails
        self.presses = 0
        self.cancelled = False

    def is_open(self) -> bool:
        if self.fails:
            raise SaveDialogError("not allowed assistive access")
        return self.open

    def press_save(self) -> None:
        self.presses += 1
        if self.works:
            (self.folder / ".com.brave.Browser.x").rename(self.folder / "report.xlsx")
            self.open = False

    def cancel(self) -> None:
        self.cancelled = True
        self.open = False


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "before.xlsx").write_text("old")
    (tmp_path / ".com.brave.Browser.x").write_text("bytes")
    return tmp_path


@pytest.fixture(autouse=True)
def brave_on_a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Save-dialog code: macOS, with a browser that asks by default."""
    monkeypatch.setenv(saving.BROWSER_ENV, "brave")
    monkeypatch.setattr(saving.sys, "platform", "darwin")
    monkeypatch.delenv("DISPLAY", raising=False)


def collect(
    folder: Path, dialog: SaveDialog, timeout: float = 10, count: int = 1
) -> list[Path]:
    clock = iter(range(1000))
    return saving.collect(
        {str(folder / "before.xlsx")},
        count=count,
        folder=folder,
        dialog=dialog,
        timeout=timeout,
        sleep=lambda _: None,
        clock=lambda: float(next(clock)),
    )


def test_presses_save_and_returns_the_finished_file(folder: Path) -> None:
    dialog = FakeDialog(folder)

    assert collect(folder, dialog) == [folder / "report.xlsx"]
    assert dialog.presses == 1 and not dialog.cancelled


def test_without_a_dialog_the_new_file_is_returned(folder: Path) -> None:
    (folder / "statement.csv").write_text("x")

    assert collect(folder, FakeDialog(folder, open_=False)) == [
        folder / "statement.csv"
    ]


def test_hidden_and_partial_files_do_not_count(folder: Path) -> None:
    (folder / "half.csv.crdownload").write_text("x")

    with pytest.raises(TimeoutError):
        collect(folder, FakeDialog(folder, open_=False), timeout=3)


def test_a_dialog_that_will_not_close_is_cancelled(folder: Path) -> None:
    dialog = FakeDialog(folder, works=False)

    with pytest.raises(SaveDialogError, match="did not close"):
        collect(folder, dialog)
    assert dialog.cancelled


def test_missing_accessibility_is_reported(folder: Path) -> None:
    with pytest.raises(SaveDialogError, match="assistive"):
        collect(folder, FakeDialog(folder, fails=True))


def test_osascript_commands_target_the_save_window() -> None:
    seen: list[list[str]] = []

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="true\n", stderr="")

    dialog = SaveDialog(run=run)

    assert dialog.is_open()
    dialog.press_save()
    script = " ".join(seen[-1])
    assert 'AXRaise" of window "Save"' in script and "keystroke return" in script


DENIED = (
    "75:95: execution error: System Events got an error: "
    "osascript is not allowed assistive access. (-25211)"
)


def denied_run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 1, stdout="", stderr=DENIED)


def test_denied_accessibility_names_the_app_to_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(saving, "responsible_app", lambda *a, **k: "Terminal")

    with pytest.raises(
        saving.AccessibilityError, match="Grant Accessibility to Terminal, then retry"
    ):
        SaveDialog(run=denied_run).is_open()


def test_other_osascript_errors_stay_plain() -> None:
    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="-1728 no window")

    with pytest.raises(SaveDialogError, match="-1728") as caught:
        SaveDialog(run=run).is_open()
    assert not isinstance(caught.value, saving.AccessibilityError)


def test_responsible_app_is_the_outermost_bundle() -> None:
    table = {
        30: (
            20,
            "/Library/Python.framework/Resources/Python.app/Contents/MacOS/Python -m x",
        ),
        20: (10, "-zsh"),
        10: (2, "login -pf me"),
        2: (1, "/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal"),
        1: (0, "/sbin/launchd"),
    }

    assert saving.responsible_app(30, table.get) == "Terminal"
    assert saving.responsible_app(1, table.get) is None


def test_preflight_raises_only_on_a_definite_refusal() -> None:
    with pytest.raises(saving.AccessibilityError):
        saving.ensure_accessibility(denied_run)

    def other(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")

    saving.ensure_accessibility(other)

    def ok(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout="3\n", stderr="")

    saving.ensure_accessibility(ok)


def test_a_hanging_ui_scripting_check_fails_fast() -> None:
    def hangs(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    with pytest.raises(saving.AccessibilityError, match="permission prompt"):
        saving.ensure_accessibility(hangs)


def test_waits_for_every_expected_file(folder: Path) -> None:
    (folder / "a.xlsx").write_text("1")

    with pytest.raises(TimeoutError, match="1 of 2"):
        collect(folder, FakeDialog(folder, open_=False), timeout=3, count=2)

    (folder / "b.xlsx").write_text("2")
    got = collect(folder, FakeDialog(folder, open_=False), count=2)
    assert {path.name for path in got} == {"a.xlsx", "b.xlsx"}


def test_watch_presses_save_until_the_model_is_done(folder: Path) -> None:
    dialog = FakeDialog(folder)
    ticks = iter([False, False, True])

    saving.watch(lambda: next(ticks), dialog=dialog, sleep=lambda _: None)

    assert dialog.presses == 1 and (folder / "report.xlsx").exists()


def test_watch_stops_quietly_without_accessibility(folder: Path) -> None:
    class NoAccess(FakeDialog):
        def is_open(self) -> bool:
            raise saving.AccessibilityError("Grant Accessibility to Terminal")

    saving.watch(lambda: False, dialog=NoAccess(folder), sleep=lambda _: None)


def test_watch_survives_a_passing_osascript_error(folder: Path) -> None:
    class Flaky(FakeDialog):
        calls = 0

        def is_open(self) -> bool:
            self.calls += 1
            if self.calls == 1:
                raise SaveDialogError("Invalid index. (-1719)")
            return super().is_open()

    dialog = Flaky(folder)
    ticks = iter([False, False, False, True])

    saving.watch(lambda: next(ticks), dialog=dialog, sleep=lambda _: None)

    assert dialog.presses == 1


def test_a_save_sheet_is_clicked_by_name() -> None:
    seen: list[str] = []

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        script = " ".join(argv)
        seen.append(script)
        out = "clicked" if "click button" in script else "sheet"
        return subprocess.CompletedProcess(argv, 0, stdout=out + "\n", stderr="")

    dialog = SaveDialog(run=run)

    assert dialog.is_open()
    dialog.press_save()
    assert 'click button "Save" of splitter group 1 of sheet 1' in seen[-1]
    assert not any("keystroke return" in script for script in seen)


# ------------------------------------------------------------ browser folders


def brave_profile(
    root: Path, preferences: dict[str, Any], name: str = "Default"
) -> Path:
    (root / name).mkdir(parents=True)
    (root / name / "Preferences").write_text(json.dumps(preferences))
    return root


def test_browser_folders_come_from_brave_preferences(tmp_path: Path) -> None:
    home = tmp_path / "Downloads"
    custom = home / "0_mix"
    user_data = brave_profile(
        tmp_path / "brave",
        {
            "download": {"default_directory": str(custom)},
            "selectfile": {"last_directory": str(custom)},
        },
    )

    assert saving.browser_folders(user_data, home) == [custom, home]


def test_browser_folders_use_the_profile_used_last(tmp_path: Path) -> None:
    home = tmp_path / "Downloads"
    user_data = brave_profile(
        tmp_path / "brave",
        {"download": {"default_directory": str(tmp_path / "work")}},
        "Profile 1",
    )
    (user_data / "Local State").write_text(
        json.dumps({"profile": {"last_used": "Profile 1"}})
    )

    assert saving.browser_folders(user_data, home) == [tmp_path / "work", home]


def test_browser_folders_fall_back_to_home_downloads(tmp_path: Path) -> None:
    home = tmp_path / "Downloads"
    broken = tmp_path / "brave"
    (broken / "Default").mkdir(parents=True)
    (broken / "Default" / "Preferences").write_text("{not json")

    assert saving.browser_folders(tmp_path / "missing", home) == [home]
    assert saving.browser_folders(broken, home) == [home]


def test_a_file_saved_to_the_configured_subfolder_is_collected(tmp_path: Path) -> None:
    home = tmp_path / "Downloads"
    custom = home / "0_mix"
    custom.mkdir(parents=True)
    (custom / "old.xlsx").write_text("old")
    before = saving.listing([custom, home])
    (custom / "transactions-report.xlsx").write_text("new")

    clock = iter(range(1000))
    got = saving.collect(
        before,
        folder=[custom, home],
        dialog=FakeDialog(custom, open_=False),
        timeout=10,
        sleep=lambda _: None,
        clock=lambda: float(next(clock)),
    )

    assert got == [custom / "transactions-report.xlsx"]


def test_unsupported_without_osascript(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(saving.shutil, "which", lambda _: None)
    assert "desktop" in (saving.unsupported_reason() or "")
    with pytest.raises(saving.UnsupportedHostError):
        saving.ensure_supported()

    monkeypatch.setattr(saving.shutil, "which", lambda _: "/usr/bin/osascript")
    assert saving.unsupported_reason() is None
    saving.ensure_supported()


def test_asks_where_to_save_unless_its_preferences_say_no(tmp_path: Path) -> None:
    assert saving.asks_where_to_save(tmp_path / "missing")
    asks = brave_profile(tmp_path / "a", {"download": {}})
    assert saving.asks_where_to_save(asks)
    quiet = brave_profile(tmp_path / "b", {"download": {"prompt_for_download": False}})
    assert not saving.asks_where_to_save(quiet)


def test_no_accessibility_check_when_brave_does_not_ask() -> None:
    saving.ensure_accessibility(denied_run, asks=lambda: False)
    with pytest.raises(saving.AccessibilityError):
        saving.ensure_accessibility(denied_run, asks=lambda: True)


def test_collects_without_touching_a_dialog_when_brave_does_not_ask(
    folder: Path,
) -> None:
    before = saving.listing(folder)
    (folder / "a.csv").write_text("1")

    files = saving.collect(
        before, folder=folder, dialog=saving.NoSaveDialog(), sleep=lambda _: None
    )
    assert [path.name for path in files] == ["a.csv"]
