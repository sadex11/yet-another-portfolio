"""The scripted browser driver: a connector's ``browser.py`` run with Playwright.

Unlike the AI driver it needs no model and no desktop. The script is::

    async def download(page, date_from, date_to, out_dir):
        ...            # click through the site
        return [path]  # files saved under out_dir, or a dict for values

It raises :class:`LoginRequired` when the site shows its login form. The browser
is a persistent profile per connector, so a login done once is kept, or an
already running Chromium when ``YAP_BROWSER_CDP`` names its DevTools endpoint
(that endpoint controls the whole browser: keep it on loopback or a tunnel).
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from yap.core import connectors
from yap.core.downloads import runner

CDP_ENV = "YAP_BROWSER_CDP"
PROFILES_ENV = "YAP_BROWSER_PROFILES"
DEFAULT_PROFILES = Path.home() / ".config" / "yap" / "browser"


class LoginRequired(RuntimeError):
    """The site wants the user to log in."""


def profile_dir(source: str) -> Path:
    root = os.environ.get(PROFILES_ENV)
    return (Path(root).expanduser() if root else DEFAULT_PROFILES) / source


@dataclass
class ScriptRun:
    """Plugs into ``run_download`` as agent and collector."""

    source: str
    staging: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="yap-")))
    files: list[Path] = field(default_factory=list)

    def run(self, date_from: date, date_to: date, timeout: float) -> runner.AgentResult:
        try:
            result = asyncio.run(
                asyncio.wait_for(self._download(date_from, date_to), timeout)
            )
        except LoginRequired as exc:
            return runner.AgentResult("login_required", str(exc) or "log in first")
        except TimeoutError:
            return runner.AgentResult("error", f"timed out after {int(timeout)}s")
        except Exception as exc:  # noqa: BLE001 - reported on the run's row
            return runner.AgentResult("error", f"{type(exc).__name__}: {exc}")
        if isinstance(result, dict):
            return runner.AgentResult("ok", "read values", data=result)
        self.files = [Path(item) for item in result]
        return runner.AgentResult("ok", f"{len(self.files)} file(s)")

    async def _download(self, date_from: date, date_to: date) -> Any:
        from playwright.async_api import async_playwright

        connector = connectors.get(self.source)
        script = connectors.module(connector, "browser")
        # A site that logs out quickly needs a window the user can type into.
        each_time = connectors.download_settings(self.source).login == "each_time"
        async with async_playwright() as driver:
            endpoint = os.environ.get(CDP_ENV)
            if endpoint:
                browser = await driver.chromium.connect_over_cdp(endpoint)
                context = browser.contexts[0]
            else:
                context = await driver.chromium.launch_persistent_context(
                    profile_dir(self.source),
                    headless=not each_time,
                    accept_downloads=True,
                )
            page = await context.new_page()
            try:
                return await script.download(page, date_from, date_to, self.staging)
            finally:
                await page.close()
                if not endpoint:
                    await context.close()

    def collect(self, before: set[str], count: int) -> Sequence[Path]:
        del before, count
        return list(self.files)
