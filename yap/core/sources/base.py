"""Protocols every network adapter implements.

The three roles are deliberately narrow:

``PriceSource``    daily closes for one asset, plus an optional live quote.
``FxSource``       EUR-base daily rates for a set of quote currencies.
``BrokerImporter`` ledger records (and optionally value snapshots) from a broker.

Adapters never construct their own HTTP session and never call ``aiohttp``
directly: they receive a :data:`Fetch` callable and a :class:`SourceCtx`. That
is the whole testability story -- see ``tests/core/fakes.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from yap.core.models import Asset, AssetClass, FxRate, LedgerRecord, PricePoint
from yap.core.sources.http import HostLimits

#: An already-retried HTTP GET/POST returning the decoded body. The production
#: implementation is ``http.fetch_with_retry(session, method, url, **kwargs)``.
Fetch = Callable[..., Awaitable[str]]


@runtime_checkable
class SourceCtx(Protocol):
    """The slice of ``SyncContext`` that source adapters are allowed to see."""

    session: Any
    limits: HostLimits
    fetch: Fetch
    today: str
    log: logging.Logger


@runtime_checkable
class PriceSource(Protocol):
    """Daily closes for one asset. ``close`` is a unit price in ``currency``."""

    name: str

    async def history(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        """Closes for every trading day in ``[start, end]``, inclusive."""
        ...

    async def latest(self, asset: Asset, ctx: SourceCtx) -> PricePoint | None:
        """The freshest quote, or ``None`` when the source has no live endpoint."""
        ...


@runtime_checkable
class FxSource(Protocol):
    """Daily FX rates. ``rate`` is units of ``quote`` per one ``base``."""

    name: str

    async def range(
        self, base: str, quotes: Sequence[str], start: str, end: str, ctx: SourceCtx
    ) -> list[FxRate]: ...


@runtime_checkable
class BrokerImporter(Protocol):
    """Pulls ledger records from a broker or platform."""

    #: Job name; also the ``transactions.source`` value written by the ledger.
    name: str
    #: Primary asset class, used for labels and logging.
    asset_class: AssetClass
    #: Every class to scan when computing the incremental cursor.
    cursor_classes: tuple[AssetClass, ...]
    #: Every ``transactions.source`` value this importer owns, legacy ones included.
    sources: tuple[str, ...]

    async def fetch(self, ctx: SourceCtx, since: str | None) -> list[LedgerRecord]: ...


@runtime_checkable
class SnapshotImporter(BrokerImporter, Protocol):
    """A broker that also reports current values or balances.

    ``BrokerJob`` always calls :meth:`fetch` before :meth:`snapshots`, so an
    implementation may cache scraped rows between the two calls.
    """

    async def snapshots(self, ctx: SourceCtx) -> list[PricePoint]: ...
