"""Everything a job needs, in one object with an explicit lifetime.

``SyncContext`` structurally satisfies ``sources.base.SourceCtx``, which is
why adapters can be handed the real context in production and a five-line
fake in tests.

Connections are opened per unit of work, never held: the Streamlit reader and
the cron writer share the file over WAL, and a long-lived writer would block
it. ``sync_context()`` owns the single ``aiohttp.ClientSession`` so that no
job can leak one.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from yap.core.config import Config, redacted_repr
from yap.core.db.connection import connect
from yap.core.sources.http import HostLimits, fetch_with_retry, make_session


class FetchAttr(Protocol):
    """``sources.base.Fetch``, spelled as a callback protocol.

    The two types are interchangeable (``tests/core/sync/test_context.py``
    asserts it in both directions), but the spelling matters here: mypy reads a
    *class attribute* annotated with a plain ``Callable`` as a method, and a
    method is read-only, so a ``fetch: Fetch`` field would make ``SyncContext``
    fail the ``SourceCtx`` protocol -- the one thing this class exists to
    satisfy. A callback protocol is seen as an ordinary settable attribute.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Awaitable[str]: ...


@dataclass(repr=False)
class SyncContext:
    """One sync run. Passed unchanged to every job and every adapter.

    Not frozen: it carries a live ``aiohttp.ClientSession``, and a run that
    wanted to swap ``fetch`` for a fake would otherwise have to rebuild the
    whole object.
    """

    #: Suppressed: this object carries ``config``, and every credential the run
    #: holds hangs off that. One ``%r`` of a context would print all of them.
    __repr__ = redacted_repr

    config: Config
    #: The database file, already resolved by the caller. ``cli.target_db()``
    #: owns that precedence (``--db``, then ``$YAP_DB``, then the config)
    #: so a ``sync`` and the ``status`` beside it can never disagree about it.
    db_path: Path
    session: Any
    limits: HostLimits
    today: str
    log: logging.Logger
    #: Overrides the coverage-derived start date when the user passes ``--since``.
    since: str | None = None
    #: ``--dry-run``: fetch everything, write nothing at all -- the orchestrator
    #: skips even the ``sync_runs`` row, so a dry run leaves no trace in the db.
    dry_run: bool = False
    #: ``--assets``: identifiers to restrict the prices job (and broker logging) to.
    asset_filter: tuple[str, ...] = ()
    #: The already-retried HTTP call every adapter uses; swapped for a fake in tests.
    fetch: FetchAttr = field(default=fetch_with_retry)

    def connect(self) -> sqlite3.Connection:
        """A fresh connection. Callers close it; nothing is held across awaits."""
        return connect(self.db_path)

    def wants_asset(self, identifier: str) -> bool:
        """Is ``identifier`` in scope for this run? Exact, case-sensitive match.

        An empty filter means "everything", which is the normal case: the
        identifiers come from ``--assets`` and are compared against
        ``assets.identifier`` verbatim, so a typo skips an asset rather than
        quietly matching a different one.
        """
        return not self.asset_filter or identifier in self.asset_filter


@asynccontextmanager
async def sync_context(
    config: Config,
    *,
    db_path: Path,
    today: str,
    log: logging.Logger,
    since: str | None = None,
    dry_run: bool = False,
    asset_filter: Sequence[str] = (),
) -> AsyncIterator[SyncContext]:
    """Build a context with a live HTTP session and close it on the way out.

    ``db_path`` and ``today`` are the caller's to decide -- the CLI resolves the
    one with ``cli.target_db(args)`` and passes the other in -- so nothing in
    the sync layer reads the environment or the clock on its own.
    """
    session = make_session()
    try:
        yield SyncContext(
            config=config,
            db_path=db_path,
            session=session,
            limits=HostLimits(),
            today=today,
            log=log,
            since=since,
            dry_run=dry_run,
            asset_filter=tuple(asset for asset in asset_filter if asset),
        )
    finally:
        # The one session of the run dies here, however the body ended.
        await session.close()
