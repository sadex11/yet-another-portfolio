"""Pick up the file the browser just downloaded, pressing the browser's Save button.

The model clicks the site's download link and stops there. Everything after
that click is deterministic and happens here:

* The browser may ask where to save (the "Ask where to save each file" setting), in
  one of two shapes. A download started in the page's own tab opens a separate
  window named "Save" whose buttons have no accessible names: it is raised and
  Return presses the default button. A download that opens a new tab (one provider's
  export) gets a sheet on the browser window, with a real "Save" button that is
  clicked by name. Both need Accessibility permission for whichever app
  started Yet Another Portfolio.
* The dialog is pressed *while* the model is still working too (:func:`watch`),
  so a source with several download clicks never piles dialogs up.
* While a download is in flight the browser writes a hidden ``.com.<browser>.*``
  (or a ``.crdownload``) file and renames it when it is done. Only a visible,
  finished file that was not there before the run counts.
* The browser does not always save to ``~/Downloads``: the folder is a browser setting,
  and the Save dialog opens in the folder used last. :func:`browser_folders`
  reads both from the browser's ``Preferences`` and every one of them is watched.
* The run never ends with the Save window still open. If Save cannot be
  pressed, the window is cancelled with Escape and the run fails, so the user
  is never left with a stray dialog.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

BROWSER_ENV = "YAP_BROWSER"


@dataclass(frozen=True)
class Browser:
    """A Chromium-based browser Claude in Chrome can drive."""

    name: str
    process: str
    mac_data: str
    linux_data: str
    #: Whether it asks where to save when its preferences do not say.
    asks_by_default: bool

    @property
    def user_data(self) -> Path:
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / self.mac_data
        return Path.home() / ".config" / self.linux_data


BROWSERS = {
    "chrome": Browser(
        "Chrome", "Google Chrome", "Google/Chrome", "google-chrome", False
    ),
    "brave": Browser(
        "Brave",
        "Brave Browser",
        "BraveSoftware/Brave-Browser",
        "BraveSoftware/Brave-Browser",
        True,
    ),
}


def browser() -> Browser:
    """``YAP_BROWSER``: ``chrome`` (default) or ``brave``."""
    name = os.environ.get(BROWSER_ENV, "chrome").lower()
    if name not in BROWSERS:
        raise SaveDialogError(f"{BROWSER_ENV} must be one of {', '.join(BROWSERS)}")
    return BROWSERS[name]


SAVE_WINDOW = "Save"
HOME_DOWNLOADS = Path.home() / "Downloads"

#: ``Preferences`` keys that name a folder a download can land in: the
#: folder the Save dialog used last, the one it opens in, the configured one.
_FOLDER_PREFERENCES: tuple[tuple[str, str], ...] = (
    ("savefile", "default_directory"),
    ("selectfile", "last_directory"),
    ("download", "default_directory"),
)

COLLECT_TIMEOUT_SECONDS = 120.0
POLL_SECONDS = 1.0

_PARTIAL_SUFFIXES = (".crdownload", ".download", ".part")


#: What macOS says when the calling app lacks Accessibility. ``-1728`` is
#: deliberately not here: it also means "no such window", a plain race.
_ACCESSIBILITY_MARKERS = ("assistive access", "-25211")

#: Prefix of the message :class:`AccessibilityError` raises; the UI shows the
#: sentence that starts with it as a hint.
ACCESSIBILITY_HINT = "Grant Accessibility to "


class SaveDialogError(RuntimeError):
    """The Save window could not be operated (usually: no Accessibility)."""


class UnsupportedHostError(RuntimeError):
    """The server is not the Mac whose browser the download has to drive."""


def unsupported_reason() -> str | None:
    """Why the AI driver cannot run on this machine, or None when it can.

    It drives the user's own browser through Claude in Chrome, so it needs that
    machine's desktop, or an agent on the machine that has one (see .remote).
    The script driver has no such limit.
    """
    if os.environ.get("YAP_AGENT"):
        return None
    if sys.platform == "darwin" and shutil.which("osascript"):
        return None
    if sys.platform != "darwin" and (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        return None
    return (
        "This machine has no desktop browser for downloads: set YAP_AGENT and run "
        "`cli agent` on the machine that has one, or download there and use the "
        "Import page."
    )


def ensure_supported() -> None:
    reason = unsupported_reason()
    if reason:
        raise UnsupportedHostError(reason)


class AccessibilityError(SaveDialogError):
    """macOS refused UI scripting: the launching app has no Accessibility."""


def _ps_lookup(pid: int) -> tuple[int, str] | None:
    """``(parent pid, command)`` of ``pid``, or None when it is gone."""
    try:
        done = subprocess.run(
            ["ps", "-o", "ppid=,command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    parts = done.stdout.strip().split(None, 1)
    if len(parts) != 2 or not parts[0].isdigit():
        return None
    return int(parts[0]), parts[1]


def responsible_app(
    pid: int | None = None,
    lookup: Callable[[int], tuple[int, str] | None] = _ps_lookup,
) -> str | None:
    """Name of the outermost ``.app`` among this process's ancestors.

    macOS gives the Accessibility permission to the app at the top of the
    launch chain (Terminal, iTerm, cmux, ...), not to ``osascript`` or Python,
    so the outermost bundle is the one to grant. None when there is none
    (a launchd agent: then the python executable itself is the one).
    """
    current = os.getpid() if pid is None else pid
    found: str | None = None
    for _ in range(32):
        entry = lookup(current)
        if entry is None:
            break
        parent, command = entry
        match = re.search(r"/([^/]+)\.app/", command)
        if match:
            found = match.group(1)
        if parent <= 1:
            break
        current = parent
    return found


def accessibility_message(app: str | None = None) -> str:
    """The actionable text for a missing Accessibility permission."""
    who = app or responsible_app() or "the app that started Yet Another Portfolio"
    return (
        f"{ACCESSIBILITY_HINT}{who}, then retry "
        "(System Settings > Privacy & Security > Accessibility; "
        "or turn off the browser's 'Ask where to save each file')"
    )


def _read_json(path: Path) -> dict[str, object]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def browser_folders(
    user_data: Path | None = None, home_downloads: Path = HOME_DOWNLOADS
) -> list[Path]:
    """Every folder a browser download can land in, most likely first.

    Read from the ``Preferences`` of the profile the browser used last (``Default``
    when unknown). ``home_downloads``, the browser's own default, is always included,
    so unreadable preferences give just that.
    """
    folders: list[Path] = []
    for preferences in _profile_preferences(user_data or browser().user_data):
        for section, key in _FOLDER_PREFERENCES:
            value = preferences.get(section)
            raw = value.get(key) if isinstance(value, dict) else None
            if isinstance(raw, str) and raw:
                folders.append(Path(raw).expanduser())
    folders.append(home_downloads)
    return list(dict.fromkeys(folders))


def _profile_preferences(user_data: Path) -> list[dict[str, object]]:
    """``Preferences`` of the profile the browser used last, then ``Default``."""
    profile = _read_json(user_data / "Local State").get("profile")
    last_used = profile.get("last_used") if isinstance(profile, dict) else None
    names = [name for name in (last_used, "Default") if isinstance(name, str) and name]
    return [
        _read_json(user_data / name / "Preferences") for name in dict.fromkeys(names)
    ]


def asks_where_to_save(user_data: Path | None = None) -> bool:
    """Whether the browser shows a Save dialog for a download.

    Its "Ask where to save each file" setting; when the preferences do not say,
    the browser's own default counts. When it is off there is no dialog to
    press and no Accessibility permission is needed. Only macOS can press it.
    """
    chosen = browser()
    preferences = _profile_preferences(user_data or chosen.user_data)
    download = preferences[0].get("download") if preferences else None
    value = download.get("prompt_for_download") if isinstance(download, dict) else None
    return chosen.asks_by_default if value is None else value is not False


class NoSaveDialog:
    """Stands in for :class:`SaveDialog` when the browser saves without asking."""

    def is_open(self) -> bool:
        return False

    def press_save(self) -> None:
        return None

    def cancel(self) -> None:
        return None


def save_dialog() -> SaveDialog | NoSaveDialog:
    """The dialog to watch: none at all when the browser does not ask (no osascript)."""
    mac = sys.platform == "darwin"
    return SaveDialog() if mac and asks_where_to_save() else NoSaveDialog()


def listing(folders: Path | Iterable[Path]) -> set[str]:
    """Full paths of everything in ``folders`` right now; missing ones are empty."""
    found: set[str] = set()
    for folder in [folders] if isinstance(folders, Path) else folders:
        try:
            found.update(str(entry) for entry in folder.iterdir())
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
    return found


def is_finished(path: Path) -> bool:
    """A visible regular file that is not a browser's in-flight placeholder."""
    name = path.name
    return (
        not name.startswith(".")
        and not name.lower().endswith(_PARTIAL_SUFFIXES)
        and path.is_file()
        and path.stat().st_size > 0
    )


def _osascript(
    lines: Iterable[str], run: Callable[..., subprocess.CompletedProcess[str]]
) -> str:
    argv = ["osascript"]
    for line in lines:
        argv += ["-e", line]
    done = run(argv, capture_output=True, text=True, timeout=20, check=False)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip() or "osascript failed"
        if any(marker in detail.lower() for marker in _ACCESSIBILITY_MARKERS):
            raise AccessibilityError(accessibility_message())
        raise SaveDialogError(detail)
    return done.stdout.strip()


def ensure_accessibility(
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    asks: Callable[[], bool] = lambda: asks_where_to_save(),
) -> None:
    """Fail fast, before a model run, when UI scripting is not allowed.

    Nothing to check when the browser saves without asking: no dialog, no scripting.

    Reading a window count of Finder needs the same permission as pressing
    Save. A definite Accessibility refusal raises, and so does a timeout:
    System Events does not answer while macOS waits for someone to answer a
    permission prompt, and every later call would hang the same way. Other
    trouble (no osascript, an odd error) is left for the real attempt.
    """
    if not asks():
        return
    try:
        _osascript(
            [
                'tell application "System Events" to tell process "Finder" '
                "to return count of windows"
            ],
            run,
        )
    except AccessibilityError:
        raise
    except subprocess.TimeoutExpired as exc:
        raise AccessibilityError(
            "System Events did not answer within "
            f"{exc.timeout:g} s; macOS is probably waiting for a permission "
            "prompt on the Mac's screen. Answer it, or: " + accessibility_message()
        ) from exc
    except (SaveDialogError, OSError, subprocess.SubprocessError):
        return


#: AppleScript reference to the Save button of a sheet on window ``w``.
_SHEET_SAVE = 'button "Save" of splitter group 1 of sheet 1 of w'
_SHEET_CANCEL = 'button "Cancel" of splitter group 1 of sheet 1 of w'


@dataclass
class SaveDialog:
    """The browser's Save dialog -- a sheet or a window -- driven through System Events."""

    run: Callable[..., subprocess.CompletedProcess[str]] = field(default=subprocess.run)

    def state(self) -> str:
        """``"sheet"``, ``"window"`` or ``"none"``."""
        return _osascript(
            [
                f'tell application "System Events" to tell process "{browser().process}"',
                "repeat with w in windows",
                f'if exists {_SHEET_SAVE} then return "sheet"',
                "end repeat",
                f'if exists window "{SAVE_WINDOW}" then return "window"',
                'return "none"',
                "end tell",
            ],
            self.run,
        )

    def is_open(self) -> bool:
        return self.state() != "none"

    def _click_sheet(self, button: str) -> bool:
        """Click ``button`` on the first window with a Save sheet; False if none."""
        out = _osascript(
            [
                f'tell application "System Events" to tell process "{browser().process}"',
                "repeat with w in windows",
                f"if exists {_SHEET_SAVE} then",
                f"click {button}",
                'return "clicked"',
                "end if",
                "end repeat",
                'return "none"',
                "end tell",
            ],
            self.run,
        )
        return out == "clicked"

    def _press_window(self, key: str) -> None:
        _osascript(
            [
                f'tell application "{browser().process}" to activate',
                f'tell application "System Events" to tell process "{browser().process}"',
                f'perform action "AXRaise" of window "{SAVE_WINDOW}"',
                "delay 0.5",
                key,
                "end tell",
            ],
            self.run,
        )

    def press_save(self) -> None:
        if not self._click_sheet(_SHEET_SAVE):
            self._press_window("keystroke return")

    def cancel(self) -> None:
        if not self._click_sheet(_SHEET_CANCEL):
            self._press_window("key code 53")  # Escape


def watch(
    done: Callable[[], bool],
    *,
    dialog: SaveDialog | NoSaveDialog | None = None,
    poll: float = POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Press Save whenever the browser asks, until ``done()`` (the model finished).

    A sheet left waiting is not harmless: when the next download asks for a
    sheet on the same window, the browser cancels the first download. So a passing
    osascript error (a window that opened or closed mid-check) is retried on
    the next poll. Only a missing Accessibility permission stops the watching;
    :func:`collect` runs afterwards and reports that properly.
    """
    dialog = dialog or save_dialog()
    while not done():
        try:
            if dialog.is_open():
                dialog.press_save()
        except AccessibilityError:
            return
        except SaveDialogError:
            pass
        sleep(poll)


def collect(
    before: set[str],
    *,
    count: int = 1,
    folder: Path | Sequence[Path] = HOME_DOWNLOADS,
    dialog: SaveDialog | NoSaveDialog | None = None,
    timeout: float = COLLECT_TIMEOUT_SECONDS,
    poll: float = POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[Path]:
    """Wait for ``count`` new finished files in ``folder``; press Save when asked.

    ``folder`` is one folder or several; ``before`` is their :func:`listing`
    from before the download click.

    Returns the new files, oldest first. Raises :class:`TimeoutError` when
    fewer arrive, and :class:`SaveDialogError` when the Save dialog was open
    but could not be pressed. In both cases a dialog still open is cancelled
    first.
    """
    dialog = dialog or save_dialog()
    folders = [folder] if isinstance(folder, Path) else list(folder)
    deadline = clock() + timeout
    presses = 0
    try:
        while True:
            fresh = [
                path
                for path in map(Path, listing(folders) - before)
                if is_finished(path)
            ]
            open_now = dialog.is_open()
            if len(fresh) >= count and not open_now:
                return sorted(fresh, key=lambda path: path.stat().st_mtime)
            if open_now:
                if presses >= count + 2:
                    raise SaveDialogError(
                        "Save window did not close after pressing Save"
                    )
                dialog.press_save()
                presses += 1
            if clock() >= deadline:
                raise TimeoutError(
                    f"{len(fresh)} of {count} new file(s) in "
                    f"{', '.join(map(str, folders))} within "
                    f"{int(timeout)}s of the download click"
                )
            sleep(poll)
    except BaseException:
        _close_quietly(dialog)
        raise


def _close_quietly(dialog: SaveDialog | NoSaveDialog) -> None:
    try:
        if dialog.is_open():
            dialog.cancel()
    except SaveDialogError:
        pass
