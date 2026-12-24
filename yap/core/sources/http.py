"""One retrying HTTP call and one throttle, shared by every network adapter.

Everything is injectable -- the session and the ``sleep`` used for backoff --
so tests are hermetic and instant.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from yap.core.redact import redact_url

#: A desktop UA. Some price sites serve a bot wall to the library default.
DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)

#: Concurrent in-flight requests per logical host (spec, "Sync engine").
#: IBKR Flex allows one request per second, so its budget is 1.
DEFAULT_LIMITS: dict[str, int] = {
    "justetf": 2,
    "frankfurter": 4,
    "cnb": 2,
    "yfinance": 4,
    "ibkr": 1,
    "coinmate": 2,
    "playwright": 1,
}

#: Budget for a host with no entry in :data:`DEFAULT_LIMITS`.
FALLBACK_LIMIT = 2


#: Characters of the body quoted in an ``HttpError`` message. The attribute
#: keeps the rest: see :class:`HttpError`.
MESSAGE_BODY_LIMIT = 200


class HttpError(RuntimeError):
    """A non-2xx response. ``url`` and ``body`` are whole; the message is safe.

    Two things are done to the message and to neither attribute.

    It is **truncated**, and the cut belongs to the message alone: a caller
    whose request carried credentials has to scrub the body before it can be
    shown -- see the Coinmate client, which POSTs its keys as form fields that a
    gateway error page is free to echo back -- and a body truncated first would
    hand that caller half a credential, which no value match can fire on.

    It is **redacted**, by :func:`redact_url`, over the URL *and* the body. A
    source that puts a credential in a query string (IBKR's Flex token) would
    otherwise leak it through any handler that logged the exception, and it is
    the page a proxy serves that quotes the request line back. Doing it here
    covers every source by construction rather than by each author remembering
    to wrap their own call. The redaction runs on the whole body, before the
    truncation: ``//user:password@`` is recognised by its trailing ``@``, so a
    cut landing inside the password would leave a fragment the pattern can no
    longer see. (The query-string pattern runs to the end of the string and
    would survive a cut either way; this one would not.)
    """

    def __init__(self, url: str, status: int, body: str = "") -> None:
        self.url = url
        self.status = status
        self.body = body
        safe_body = redact_url(body)[:MESSAGE_BODY_LIMIT]
        super().__init__(f"HTTP {status} for {redact_url(url)}: {safe_body}")


@dataclass
class HostLimits:
    """Named semaphores, created lazily so the object is loop-agnostic."""

    limits: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_LIMITS))
    _sems: dict[str, asyncio.Semaphore] = field(default_factory=dict, repr=False)

    def sem(self, key: str) -> asyncio.Semaphore:
        sem = self._sems.get(key)
        if sem is None:
            sem = asyncio.Semaphore(self.limits.get(key, FALLBACK_LIMIT))
            self._sems[key] = sem
        return sem


async def fetch_with_retry(
    session: Any,
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    data: Any = None,
    headers: Mapping[str, str] | None = None,
    retries: int = 3,
    backoff: Sequence[float] = (1, 2, 4),
    retry_statuses: Sequence[int] = (429, 500, 502, 503, 504),
    timeout: float = 30,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> str:
    """GET/POST ``url`` and return the decoded body, retrying transient failures.

    Retries only on ``retry_statuses`` and on transport/timeout errors. Any
    other 4xx is a caller bug or a dead URL and is raised immediately.
    """
    last: BaseException | None = None
    for attempt in range(retries):
        try:
            async with session.request(
                method,
                url,
                params=params,
                data=data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    raise HttpError(url, resp.status, body)
                return body
        except HttpError as exc:
            if exc.status not in retry_statuses:
                raise
            last = exc
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            last = exc
        if attempt < retries - 1:
            await sleep(backoff[min(attempt, len(backoff) - 1)])
    assert last is not None
    raise last


def make_session(
    *, timeout: float = 30, headers: Mapping[str, str] | None = None
) -> aiohttp.ClientSession:
    """The only place production code builds a ``ClientSession``. TLS stays on."""
    connector = aiohttp.TCPConnector(limit=16, ttl_dns_cache=300)
    return aiohttp.ClientSession(
        connector=connector,
        timeout=aiohttp.ClientTimeout(total=timeout),
        headers={"User-Agent": DEFAULT_UA, **(headers or {})},
    )
