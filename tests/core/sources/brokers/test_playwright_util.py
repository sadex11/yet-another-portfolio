"""The overlay dismissal, the failure dump and the lifecycle of ``launch()``.

No test here starts a browser. ``dismiss_cookiebot`` and ``dump_on_failure``
are duck-typed, so a five-method fake page exercises them completely; the
``launch()`` tests put a fake ``playwright.async_api`` module into
``sys.modules`` (via ``monkeypatch.setitem``, so it is removed again) and drive
the whole start/launch/close sequence against it. The leak the legacy importers
shipped for months is the reason this module exists, so it is asserted rather
than read.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import types
from pathlib import Path

import pytest

from yap.core.sources.brokers import playwright_util
from yap.core.sources.brokers.playwright_util import (
    COOKIEBOT_ACCEPT,
    _DEFAULT_MAX_AGE_DAYS,
    _sweep_debug_dir,
    dismiss_cookiebot,
    dump_on_failure,
    launch,
)


class FakeLocator:
    def __init__(self, selector: str, page: FakePage) -> None:
        self._selector = selector
        self._page = page

    async def wait_for(self, *, state: str, timeout: float) -> None:
        if self._selector not in self._page.visible:
            raise TimeoutError(f"{self._selector} not visible")

    async def click(self, *, timeout: float) -> None:
        self._page.clicked.append(self._selector)


class FakePage:
    def __init__(self, visible: tuple[str, ...] = ()) -> None:
        self.visible = set(visible)
        self.clicked: list[str] = []
        self.screenshots: list[Path] = []

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(selector, self)

    async def content(self) -> str:
        return "<html><body>captured</body></html>"

    async def screenshot(self, *, path: str, full_page: bool = True) -> None:
        self.screenshots.append(Path(path))
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n")


class UnclickableLocator(FakeLocator):
    """The overlay is there and visible, but it swallows the click."""

    async def click(self, *, timeout: float) -> None:
        raise RuntimeError("intercepted by <div id='CybotCookiebotDialogBodyUnderlay'>")


class UnclickablePage(FakePage):
    def locator(self, selector: str) -> FakeLocator:
        return UnclickableLocator(selector, self)


class SurrogatePage(FakePage):
    """A page whose content cannot be encoded as UTF-8.

    An unpaired surrogate is exactly what a broken -- or hostile -- page can put
    in front of ``write_text(..., encoding="utf-8")``, which raises
    ``UnicodeEncodeError``: a ``ValueError``, not an ``OSError``.
    """

    async def content(self) -> str:
        return "<html><body>\ud800</body></html>"


class WrongTypePage(FakePage):
    """A page whose ``content()`` does not return a string at all."""

    async def content(self) -> str:
        return 42  # type: ignore[return-value]


class DeadPage:
    """What a page looks like once the browser behind it has gone away."""

    async def content(self) -> str:
        raise RuntimeError("Target page, context or browser has been closed")

    async def screenshot(self, *, path: str, full_page: bool = True) -> None:
        raise RuntimeError("Target page, context or browser has been closed")


class Boom(Exception):
    """What the scrape raises when the DOM has moved under it."""


class CloseFailure(Exception):
    """What Playwright raises when a handle will not shut down."""


class FakeHandle:
    """A Playwright handle that records its own close in the shared log."""

    def __init__(self, world: FakeWorld, label: str) -> None:
        self._world = world
        self._label = label
        self.closed = False

    async def close(self) -> None:
        self._world.events.append(f"close {self._label}")
        self.closed = True
        error = self._world.close_errors.get(self._label)
        if error is not None:
            raise error


class FakeBrowserPage(FakeHandle):
    def set_default_timeout(self, timeout: float) -> None:
        self._world.default_timeout = timeout


class FakeContext(FakeHandle):
    async def new_page(self) -> FakeBrowserPage:
        self._world.events.append("new_page")
        return self._world.page


class FakeBrowser(FakeHandle):
    async def new_context(self) -> FakeContext:
        self._world.events.append("new_context")
        return self._world.context


class FakeChromium:
    def __init__(self, world: FakeWorld) -> None:
        self._world = world

    async def launch(self, *, headless: bool) -> FakeBrowser:
        self._world.events.append("launch")
        self._world.headless = headless
        return self._world.browser


class FakeAsyncPlaywright:
    """What ``async_playwright()`` returns: an async context manager."""

    def __init__(self, world: FakeWorld) -> None:
        self._world = world
        self.chromium = FakeChromium(world)

    async def __aenter__(self) -> FakeAsyncPlaywright:
        self._world.events.append("start")
        return self

    async def __aexit__(self, *exc_info: object) -> bool:
        self._world.events.append("stop")
        return False


class FakeWorld:
    """One browser session's worth of fakes, plus the log of what happened."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.close_errors: dict[str, Exception] = {}
        self.headless: bool | None = None
        self.default_timeout: float | None = None
        self.page = FakeBrowserPage(self, "page")
        self.context = FakeContext(self, "context")
        self.browser = FakeBrowser(self, "browser")

    def async_playwright(self) -> FakeAsyncPlaywright:
        return FakeAsyncPlaywright(self)

    @property
    def closes(self) -> list[str]:
        return [event for event in self.events if event.startswith("close ")]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeWorld:
    """Stand a fake ``playwright.async_api`` in for the real one.

    ``monkeypatch.setitem`` puts back whatever was in ``sys.modules`` before
    (including nothing at all), so no other test sees the fake.
    """
    fake = FakeWorld()
    module = types.ModuleType("playwright.async_api")
    setattr(module, "async_playwright", fake.async_playwright)
    monkeypatch.setitem(sys.modules, "playwright.async_api", module)
    return fake


def test_launch_yields_a_page_and_closes_in_order(world: FakeWorld) -> None:
    async def scenario() -> object:
        async with launch(headless=False, timeout_ms=1234) as page:
            world.events.append("body")
            return page

    page = asyncio.run(scenario())

    assert page is world.page
    assert world.headless is False
    assert world.default_timeout == 1234
    assert world.events == [
        "start",
        "launch",
        "new_context",
        "new_page",
        "body",
        "close page",
        "close context",
        "close browser",
        "stop",
    ]


def test_launch_defaults_to_a_headless_browser(world: FakeWorld) -> None:
    async def scenario() -> None:
        async with launch():
            pass

    asyncio.run(scenario())

    assert world.headless is True
    assert world.default_timeout == 30_000


def test_launch_closes_everything_when_the_body_raises(world: FakeWorld) -> None:
    """The whole point: the legacy importers leaked a Chromium on every error."""
    boom = Boom("the products table is gone")

    async def scenario() -> None:
        async with launch():
            raise boom

    with pytest.raises(Boom) as caught:
        asyncio.run(scenario())

    assert caught.value is boom
    assert world.closes == ["close page", "close context", "close browser"]
    assert world.browser.closed


def test_launch_does_not_let_a_failing_close_mask_the_real_error(
    world: FakeWorld,
) -> None:
    """A close that blows up must not replace the exception on its way out."""
    world.close_errors["page"] = CloseFailure("page already detached")
    world.close_errors["browser"] = CloseFailure("browser already gone")
    boom = Boom("the products table is gone")

    async def scenario() -> None:
        async with launch():
            raise boom

    with pytest.raises(Boom) as caught:
        asyncio.run(scenario())

    assert caught.value is boom
    assert caught.value.__context__ is None
    # A failing close does not stop the remaining handles from being closed.
    assert world.closes == ["close page", "close context", "close browser"]


def test_launch_survives_a_failing_close_on_the_happy_path(world: FakeWorld) -> None:
    world.close_errors = {
        "page": CloseFailure("page"),
        "context": CloseFailure("context"),
        "browser": CloseFailure("browser"),
    }

    async def scenario() -> None:
        async with launch():
            pass

    asyncio.run(scenario())

    assert world.closes == ["close page", "close context", "close browser"]


def test_dismiss_clicks_the_allow_all_button_when_it_is_there() -> None:
    page = FakePage(visible=(COOKIEBOT_ACCEPT,))

    clicked = asyncio.run(dismiss_cookiebot(page, timeout_ms=1))

    assert clicked == COOKIEBOT_ACCEPT
    assert page.clicked == [COOKIEBOT_ACCEPT]


def test_dismiss_falls_through_to_the_next_selector() -> None:
    page = FakePage(visible=("#CybotCookiebotDialogBodyButtonDecline",))

    clicked = asyncio.run(dismiss_cookiebot(page, timeout_ms=1))

    assert clicked == "#CybotCookiebotDialogBodyButtonDecline"
    assert page.clicked == ["#CybotCookiebotDialogBodyButtonDecline"]


def test_dismiss_returns_none_when_there_is_no_banner() -> None:
    page = FakePage()

    assert asyncio.run(dismiss_cookiebot(page, timeout_ms=1)) is None
    assert page.clicked == []


def test_dismiss_never_clicks_twice() -> None:
    page = FakePage(
        visible=(COOKIEBOT_ACCEPT, "#CybotCookiebotDialogBodyButtonDecline")
    )

    asyncio.run(dismiss_cookiebot(page, timeout_ms=1))

    assert len(page.clicked) == 1


def test_dismiss_tries_the_selectors_in_order() -> None:
    assert playwright_util.COOKIEBOT_SELECTORS[0] == COOKIEBOT_ACCEPT
    assert len(set(playwright_util.COOKIEBOT_SELECTORS)) == len(
        playwright_util.COOKIEBOT_SELECTORS
    )


def test_dismiss_reports_an_overlay_it_cannot_click() -> None:
    """A visible-but-unclickable banner is the 2026-09-07 bug; do not swallow it."""
    page = UnclickablePage(visible=(COOKIEBOT_ACCEPT,))

    with pytest.raises(RuntimeError, match="intercepted"):
        asyncio.run(dismiss_cookiebot(page, timeout_ms=1))


def test_dump_writes_html_and_a_screenshot(tmp_path: Path) -> None:
    page = FakePage()

    html_path, png_path = asyncio.run(dump_on_failure(page, "fund_house", tmp_path))

    assert html_path.parent == tmp_path and png_path.parent == tmp_path
    assert html_path.name.startswith("fund_house-") and html_path.suffix == ".html"
    assert png_path.suffix == ".png"
    assert html_path.read_text(encoding="utf-8") == "<html><body>captured</body></html>"
    assert png_path.read_bytes().startswith(b"\x89PNG")


def test_dump_creates_the_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "debug"

    asyncio.run(dump_on_failure(FakePage(), "bond_shop", target))

    assert target.is_dir()


def test_dump_never_overwrites_an_earlier_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two failures inside the same second must leave two pairs of files."""
    monkeypatch.setattr(playwright_util, "_timestamp", lambda: "20260907T183000Z")

    first = asyncio.run(dump_on_failure(FakePage(), "fund_house", tmp_path))
    second = asyncio.run(dump_on_failure(FakePage(), "fund_house", tmp_path))

    assert set(first).isdisjoint(second)
    assert all(path.exists() for path in (*first, *second))


def test_dump_falls_back_to_the_debug_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(playwright_util, "DEBUG_DIR", tmp_path / "debug")

    html_path, png_path = asyncio.run(dump_on_failure(FakePage(), "fund_house"))

    assert html_path.parent == tmp_path / "debug"
    assert png_path.parent == tmp_path / "debug"


def test_dump_does_not_raise_when_the_page_is_already_dead(tmp_path: Path) -> None:
    """A diagnostic that throws while handling a failure destroys the real error."""
    html_path, png_path = asyncio.run(
        dump_on_failure(DeadPage(), "fund_house", tmp_path)
    )

    assert html_path.parent == tmp_path and png_path.parent == tmp_path
    assert html_path.exists()
    assert not png_path.exists()


def test_dump_survives_content_that_is_not_valid_utf8(tmp_path: Path) -> None:
    """An unpaired surrogate must not turn a scrape failure into an encoding one."""
    html_path, png_path = asyncio.run(
        dump_on_failure(SurrogatePage(), "fund_house", tmp_path)
    )

    assert html_path.exists() and png_path.exists()
    assert "captured" not in html_path.read_text(encoding="utf-8")
    assert html_path.read_bytes().startswith(b"<html>")


def test_dump_survives_content_that_is_not_a_string(tmp_path: Path) -> None:
    html_path, png_path = asyncio.run(
        dump_on_failure(WrongTypePage(), "fund_house", tmp_path)
    )

    assert html_path.parent == tmp_path and png_path.parent == tmp_path
    assert png_path.exists()


def test_dump_keeps_a_hostile_name_inside_the_directory(tmp_path: Path) -> None:
    target = tmp_path / "debug"

    html_path, png_path = asyncio.run(
        dump_on_failure(FakePage(), "../../escaped", target)
    )

    assert html_path.parent == target and png_path.parent == target
    assert ".." not in html_path.name and "/" not in html_path.name
    assert html_path.exists()


def test_dump_survives_a_name_no_filesystem_would_accept(tmp_path: Path) -> None:
    """Even naming the file must not raise: ``exists()`` on a 5000-character
    path raises ``OSError: File name too long`` before anything is written."""
    boom = Boom("the products table is gone")
    written: list[Path] = []

    async def scenario() -> None:
        try:
            raise boom
        except Boom:
            written.extend(await dump_on_failure(FakePage(), "x" * 5000, tmp_path))
            raise

    with pytest.raises(Boom) as caught:
        asyncio.run(scenario())

    assert caught.value is boom
    assert caught.value.__context__ is None
    assert [path.parent for path in written] == [tmp_path, tmp_path]
    assert all(len(path.name) < 200 for path in written)


def test_the_fallback_dump_name_is_unique_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persistently broken directory reaches the fallback on every call."""

    def explode(target: Path, name: str) -> tuple[Path, Path]:
        raise OSError("no path can be built here")

    monkeypatch.setattr(playwright_util, "_free_paths", explode)

    first = asyncio.run(dump_on_failure(FakePage(), "fund_house", tmp_path))
    second = asyncio.run(dump_on_failure(FakePage(), "fund_house", tmp_path))

    assert set(first).isdisjoint(second)
    assert all(path.name.startswith("dump-") for path in (*first, *second))
    assert all(path.exists() for path in (*first, *second))


def test_dismiss_says_at_debug_level_why_a_selector_was_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A dead page must not look like "no banner here" with nothing logged."""
    page = FakePage()

    with caplog.at_level(logging.DEBUG, logger="yap.playwright"):
        assert asyncio.run(dismiss_cookiebot(page, timeout_ms=1)) is None

    assert COOKIEBOT_ACCEPT in caplog.text
    assert "TimeoutError" in caplog.text


def test_the_module_does_not_import_playwright_eagerly() -> None:
    """Importing the helpers must stay cheap and must not need a browser."""
    source = Path(playwright_util.__file__).read_text(encoding="utf-8")
    top_level = [
        line
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "playwright" in line
    ]

    assert top_level == []


def _backdate(path: Path, days: float) -> None:
    """Set ``path``'s mtime (and atime) ``days`` into the past."""
    stamp = time.time() - days * 86_400
    os.utime(path, (stamp, stamp))


def test_sweep_removes_old_dumps_and_keeps_new_ones(tmp_path: Path) -> None:
    old_html = tmp_path / "fund_house-20260101T000000Z.html"
    old_png = tmp_path / "fund_house-20260101T000000Z.png"
    new_html = tmp_path / "fund_house-20260922T000000Z.html"
    new_png = tmp_path / "fund_house-20260922T000000Z.png"
    for path in (old_html, old_png, new_html, new_png):
        path.write_text("x")
    _backdate(old_html, _DEFAULT_MAX_AGE_DAYS + 5)
    _backdate(old_png, _DEFAULT_MAX_AGE_DAYS + 5)

    _sweep_debug_dir(tmp_path)

    assert not old_html.exists()
    assert not old_png.exists()
    assert new_html.exists()
    assert new_png.exists()


def test_sweep_honors_a_custom_max_age(tmp_path: Path) -> None:
    """A five-day-old file survives the default threshold but not a shorter one."""
    dump = tmp_path / "fund_house-20260901T000000Z.html"
    dump.write_text("x")
    _backdate(dump, 5)

    _sweep_debug_dir(tmp_path)
    assert dump.exists()

    _sweep_debug_dir(tmp_path, max_age_days=3)
    assert not dump.exists()


def test_dump_on_failure_sweeps_old_dumps_as_a_side_effect(tmp_path: Path) -> None:
    """A fresh dump write cleans up dumps a previous run left behind."""
    stale_html = tmp_path / "fund_house-20260101T000000Z.html"
    stale_png = tmp_path / "fund_house-20260101T000000Z.png"
    stale_html.write_text("stale")
    stale_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    _backdate(stale_html, _DEFAULT_MAX_AGE_DAYS + 1)
    _backdate(stale_png, _DEFAULT_MAX_AGE_DAYS + 1)

    html_path, png_path = asyncio.run(
        dump_on_failure(FakePage(), "fund_house", tmp_path)
    )

    assert not stale_html.exists()
    assert not stale_png.exists()
    assert html_path.exists()
    assert png_path.exists()


def test_sweep_on_a_missing_directory_is_a_noop(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"

    _sweep_debug_dir(missing)  # must not raise

    assert not missing.exists()


def test_sweep_never_touches_files_it_did_not_create(tmp_path: Path) -> None:
    old_dump = tmp_path / "fund_house-20260101T000000Z.html"
    old_dump.write_text("x")
    _backdate(old_dump, _DEFAULT_MAX_AGE_DAYS + 5)

    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("do not touch")
    _backdate(unrelated, _DEFAULT_MAX_AGE_DAYS + 5)

    subdir = tmp_path / "some-subdir"
    subdir.mkdir()
    _backdate(subdir, _DEFAULT_MAX_AGE_DAYS + 5)

    _sweep_debug_dir(tmp_path)

    assert not old_dump.exists()
    assert unrelated.exists()
    assert unrelated.read_text() == "do not touch"
    assert subdir.exists()
