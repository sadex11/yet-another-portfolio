"""Fakes that stand in for aiohttp and for ``yap.core.sources.base.Fetch``.

Tests never open a socket. Adapters take an injected ``fetch`` callable or an
injected session object, and these classes provide both shapes:

* :class:`FakeSession` mimics ``aiohttp.ClientSession.request`` closely enough
  for :func:`yap.core.sources.http.fetch_with_retry` -- a *synchronous*
  call returning an async context manager whose ``__aenter__`` yields an object
  with ``.status`` and ``await .text()``.
* :class:`FakeFetch` mimics the already-retried ``Fetch`` callable that every
  source adapter receives, so source tests never re-test the retry loop.

Both record their calls, so a test can assert on the URL and query parameters
that were actually built.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from yap.core.sources.http import HostLimits

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "http"


def http_fixture(name: str) -> str:
    """Read a recorded HTTP body from ``tests/fixtures/http/``."""
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeResponse:
    """An ``aiohttp`` response stand-in usable as an async context manager."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return self._body

    async def json(self) -> Any:
        return json.loads(self._body)

    async def __aenter__(self) -> FakeResponse:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return False


class FakeSession:
    """Serves queued responses; a queued ``Exception`` is raised instead."""

    def __init__(self, responses: Sequence[FakeResponse | Exception]) -> None:
        self._queue: list[FakeResponse | Exception] = list(responses)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        kwargs.pop("timeout", None)
        self.calls.append(
            (method, url, {k: v for k, v in kwargs.items() if v is not None})
        )
        assert self._queue, f"unexpected request: {method} {url}"
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeFetch:
    """A ``Fetch`` stand-in: returns queued bodies, raises queued exceptions."""

    def __init__(self, bodies: Sequence[str | Exception]) -> None:
        self._queue: list[str | Exception] = list(bodies)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def __call__(self, session: Any, method: str, url: str, **kwargs: Any) -> str:
        self.calls.append(
            (method, url, {k: v for k, v in kwargs.items() if v is not None})
        )
        assert self._queue, f"unexpected fetch: {method} {url}"
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeCtx:
    """Structurally a ``SourceCtx``: everything an adapter is allowed to see.

    ``db_path`` and ``config`` are optional extras the broker importers need
    (they call ``ctx.connect()`` and read ``ctx.config.<section>``); leave them
    out for the price and FX adapters, which never touch the database.
    """

    def __init__(
        self,
        fetch: Any = None,
        *,
        today: str = "2026-09-10",
        session: Any = None,
        limits: HostLimits | None = None,
        log: logging.Logger | None = None,
        db_path: Path | None = None,
        config: Any = None,
    ) -> None:
        self.fetch = fetch
        self.today = today
        self.session = session
        self.limits = limits or HostLimits()
        self.log = log or logging.getLogger("yap.test")
        self.db_path = db_path
        self.config = config

    def connect(self) -> Any:
        """A connection to ``db_path``, matching ``SyncContext.connect``."""
        from yap.core.db.connection import connect

        assert self.db_path is not None, "pass db_path=core_db to use ctx.connect()"
        return connect(self.db_path)


def records_sleep() -> tuple[Callable[[float], Coroutine[Any, Any, None]], list[float]]:
    """An ``asyncio.sleep`` stand-in plus the list of delays it was asked for."""
    slept: list[float] = []

    async def sleep(delay: float) -> None:
        slept.append(delay)

    return sleep, slept
