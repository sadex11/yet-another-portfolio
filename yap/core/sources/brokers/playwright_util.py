"""Shared Playwright helpers for the sync connectors that drive a website.

Cookie banners get dismissed, failures leave a redacted dump behind, and every
browser is closed on the way out.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from yap.core.db.connection import private_dir

if TYPE_CHECKING:  # pragma: no cover - types only, never imported at runtime
    from playwright.async_api import Page

#: "Allow all" in the Cookiebot dialog; the overlay swallows clicks until it goes.
COOKIEBOT_ACCEPT = "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowallSelection"
#: Tried in order; the first visible one is clicked and wins.
COOKIEBOT_SELECTORS: tuple[str, ...] = (
    COOKIEBOT_ACCEPT,
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
    "#CybotCookiebotDialogBodyButtonAccept",
    "#CybotCookiebotDialogBodyButtonDecline",
)
#: Where a failed scrape leaves its evidence.
DEBUG_DIR = Path.home() / ".config" / "yap" / "debug"

#: How many same-second dumps of one importer get a distinct name before the
#: helper gives up on counting and stamps the sub-second clock into the name.
_MAX_COLLISIONS = 1000
#: Everything a dump's ``name`` may not contain -- separators above all.
_UNSAFE_IN_NAME = re.compile(r"[^A-Za-z0-9._-]+")
#: A diagnostic filename needs no more than this, and every filesystem has a
#: limit: an unbounded name makes even ``Path.exists()`` raise ENAMETOOLONG.
_MAX_NAME_CHARS = 80
#: Last-ditch name, for when building a real one failed.
_FALLBACK_NAME = "dump"

#: How long a dump earns a place on disk before the next dump sweeps it away.
#: Dumps are diagnostics for a human to review after a scrape breaks, and that
#: review often happens on a weekly cadence rather than the same day -- but an
#: unattended machine that imports daily must not accumulate dumps forever.
#: Two weeks gives a slow-to-notice regression time to be found while keeping
#: the directory bounded.
_DEFAULT_MAX_AGE_DAYS = 14
#: The only extensions :func:`dump_on_failure` ever writes; the sweep uses the
#: same list so it can never touch a file this module did not create.
_DUMP_SUFFIXES = (".html", ".png")

_log = logging.getLogger("yap.playwright")


@asynccontextmanager
async def launch(
    *, headless: bool = True, timeout_ms: int = 30_000
) -> AsyncIterator[Page]:
    """Yield a page and close the page, context and browser whatever happens.

    The three ``finally`` blocks are the point: the legacy importers closed on
    the happy path only, so a single raised exception left a headless Chromium
    behind for the rest of the machine's uptime. A failure to close is logged
    and swallowed, because it must never replace the exception that is already
    on its way out.
    """
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=headless)
        try:
            context = await browser.new_context()
            try:
                page = await context.new_page()
                page.set_default_timeout(timeout_ms)
                try:
                    yield page
                finally:
                    await _close_quietly(page, "page")
            finally:
                await _close_quietly(context, "context")
        finally:
            await _close_quietly(browser, "browser")


async def dismiss_cookiebot(page: Any, *, timeout_ms: int = 5_000) -> str | None:
    """Click the first visible consent button; return its selector, or ``None``.

    A selector that never becomes visible is simply not this page's banner, so
    the timeout means "try the next one". A button that *is* visible and still
    refuses the click is the bug this helper exists for, so that error is left
    to propagate rather than swallowed into a silent empty import.

    Cost: a page with no banner at all waits ``timeout_ms`` on every selector,
    so the default is ``len(COOKIEBOT_SELECTORS) * 5 s`` of dead time. Callers
    that expect a clean page should pass a short ``timeout_ms`` (a second or
    two is plenty for a dialog that is already rendered).
    """
    for selector in COOKIEBOT_SELECTORS:
        locator = page.locator(selector)
        try:
            await locator.wait_for(state="visible", timeout=timeout_ms)
        except Exception as exc:  # noqa: BLE001 - playwright's own TimeoutError
            # Say why, at debug level: "no banner" and "the page died under us"
            # otherwise both look like a silent ``None`` to the caller.
            _log.debug("skipping %s (%s)", selector, type(exc).__name__)
            continue
        await locator.click(timeout=timeout_ms)
        _log.debug("dismissed the consent dialog via %s", selector)
        return selector
    return None


async def dump_on_failure(
    page: Any, name: str, directory: Path | None = None
) -> tuple[Path, Path]:
    """Write ``<name>-<timestamp>.html`` and ``.png`` so a DOM change is diagnosable.

    Never raises -- it is called while a real error is on its way out, and a
    diagnostic that throws destroys the thing it was meant to explain, so every
    step swallows *everything* and the log reports what was actually written.
    The page's own content is hostile input here (an unpaired surrogate is not
    encodable, a broken page may not even return a string), so the HTML is
    written with ``errors="replace"`` rather than trusted.

    Never overwrites an earlier dump, and ``name`` is sanitised so it cannot
    lead the dump out of ``directory``. The files may hold page content -- they
    are local diagnostics on the user's own machine -- but the log lines name
    nothing but the paths, so no credential can reach a log.
    """
    target = directory if directory is not None else DEBUG_DIR
    try:
        private_dir(target)
    except Exception as exc:  # noqa: BLE001 - report, never raise
        _log.warning("could not create %s (%s)", target, type(exc).__name__)

    try:
        html_path, png_path = _free_paths(target, _safe_name(name))
    except Exception as exc:  # noqa: BLE001 - even naming the files must not raise
        _log.warning("could not name a dump under %s (%s)", target, type(exc).__name__)
        html_path, png_path = _fallback_paths(target)

    try:
        html = await page.content()
    except Exception as exc:  # noqa: BLE001 - the page may already be gone
        html = f"<!-- page.content() failed: {exc!r} -->"
        _log.warning(
            "could not capture the HTML for %s (%s)", html_path, type(exc).__name__
        )
    try:
        html_path.write_text(str(html), encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - report, never raise
        _log.warning("could not write %s (%s)", html_path, type(exc).__name__)

    try:
        await page.screenshot(path=str(png_path), full_page=True)
    except Exception as exc:  # noqa: BLE001 - a dead page cannot be photographed
        _log.warning(
            "could not capture a screenshot at %s (%s)", png_path, type(exc).__name__
        )

    try:
        written = [str(path) for path in (html_path, png_path) if path.exists()]
    except Exception as exc:  # noqa: BLE001 - even the summary must not raise
        _log.warning(
            "could not stat the dump under %s (%s)", target, type(exc).__name__
        )
        written = []
    if written:
        _log.warning("saved failure artefacts: %s", ", ".join(written))
    else:
        _log.warning("the failure dump under %s wrote nothing", target)

    _sweep_debug_dir(target)
    return html_path, png_path


def _sweep_debug_dir(
    directory: Path, *, max_age_days: int = _DEFAULT_MAX_AGE_DAYS
) -> None:
    """Delete this module's own dump files once they are older than ``max_age_days``.

    Called after every dump write, so the directory self-limits over time
    without needing a separate cron job. Never raises -- it runs on the same
    path as :func:`dump_on_failure`, which must not fail because its own
    housekeeping did.

    Only files directly under ``directory`` whose suffix is ``.html`` or
    ``.png`` are considered: those are the only files this module ever
    writes there (see :data:`_DUMP_SUFFIXES`), so anything else -- a
    differently-named file, a subdirectory, something a person left in the
    debug folder -- is left alone regardless of its age. The scan is not
    recursive, matching how :func:`dump_on_failure` only ever writes flat
    into ``directory``.

    A missing ``directory`` is not swept because there is nothing to sweep;
    that is not an error.
    """
    try:
        if not directory.is_dir():
            return
        cutoff = datetime.now(tz=UTC) - timedelta(days=max_age_days)
        for path in directory.iterdir():
            try:
                if not path.is_file() or path.suffix not in _DUMP_SUFFIXES:
                    continue
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
                if mtime < cutoff:
                    path.unlink(missing_ok=True)
            except (
                Exception
            ) as exc:  # noqa: BLE001 - one bad file must not stop the sweep
                _log.debug("could not sweep %s (%s)", path, type(exc).__name__)
    except Exception as exc:  # noqa: BLE001 - housekeeping must never raise
        _log.warning("could not sweep %s (%s)", directory, type(exc).__name__)


def _fallback_paths(target: Path) -> tuple[Path, Path]:
    """The last-ditch pair, still distinct from the last one.

    A broken target directory reaches this on every call, so a fixed name would
    have each failure overwrite the one before it -- and the ordinary collision
    handling in :func:`_free_paths` is exactly what could not run. The stamp
    carries microseconds for that reason, and building it cannot raise: "never
    raise" outranks "never overwrite", but here both fit.
    """
    try:
        stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    except Exception as exc:  # noqa: BLE001 - not even the clock may raise here
        _log.warning("could not stamp the fallback dump (%s)", type(exc).__name__)
        stamp = "unstamped"
    return (
        target / f"{_FALLBACK_NAME}-{stamp}.html",
        target / f"{_FALLBACK_NAME}-{stamp}.png",
    )


def _safe_name(name: str) -> str:
    """Reduce ``name`` to something that cannot leave the dump directory.

    Today's callers pass a connector's own literal name, but a
    name is not a path component until it has been made into one: ``"../x"``
    would otherwise write outside ``DEBUG_DIR``, and a name of a few thousand
    characters makes even ``Path.exists()`` raise ``ENAMETOOLONG`` -- inside a
    helper whose whole job is not to raise.
    """
    cleaned = _UNSAFE_IN_NAME.sub("-", name).strip(".-")[:_MAX_NAME_CHARS]
    return cleaned.strip(".-") or _FALLBACK_NAME


def _timestamp() -> str:
    """The dump name's second-resolution stamp; patched in tests."""
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _free_paths(target: Path, name: str) -> tuple[Path, Path]:
    """An ``.html``/``.png`` pair in ``target`` that does not exist yet.

    Two failures inside the same second must not silently overwrite each other,
    so the second one gets a counter; a pathological run gets the sub-second
    clock rather than an unbounded search.
    """
    stamp = _timestamp()
    for attempt in range(_MAX_COLLISIONS):
        suffix = "" if attempt == 0 else f"-{attempt + 1}"
        pair = (
            target / f"{name}-{stamp}{suffix}.html",
            target / f"{name}-{stamp}{suffix}.png",
        )
        if not any(path.exists() for path in pair):
            return pair
    unique = f"{name}-{stamp}-{datetime.now(tz=UTC).timestamp():.6f}"
    return target / f"{unique}.html", target / f"{unique}.png"


async def _close_quietly(closable: Any, what: str) -> None:
    """Close one of Playwright's handles, logging rather than raising."""
    try:
        await closable.close()
    except Exception as exc:  # noqa: BLE001 - never mask the caller's exception
        _log.warning("could not close the %s (%s)", what, type(exc).__name__)
