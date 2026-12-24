"""One job wrapper around every ``BrokerImporter``.

The importer does the talking; this decides *from when* and writes what comes
back. Errors are allowed to propagate: the orchestrator's guard turns them
into a ``failed`` ``sync_runs`` row, which is the whole point of not
swallowing them here. What this module adds on the way out is a single
redacted log line naming the step that failed -- a broker's credential travels
in a query string, so nothing here quotes a URL.

An importer may also expose ``asset_updates`` (``asset_id -> fields``) after
``fetch()``: metadata it read about assets the ledger already holds, applied
with ``assets_repo.update_fields`` once the records are written and never on a
dry run.

``fetch()`` is always awaited before ``snapshots()``, so a Playwright importer
can scrape once and answer both from the same page load. ``snapshots()`` is
optional and is simply absent on a broker with no balances endpoint.

The importer's own ``details`` are merged into the job's, once after each
phase: after ``fetch()`` and again after ``snapshots()``. Once is not enough
in either direction -- an importer rewrites the dict on every call
(:class:`~yap.core.sources.brokers.ibkr.IbkrImporter` rebinds it), so a
reference taken before ``fetch()`` reports the previous run's findings, and a
copy taken before ``snapshots()`` misses everything the balances phase found:
a wallet that reported nothing would leave ``snapshots: 0`` in the journal
with no explanation beside it. The merges accumulate, so what one phase
recorded survives the next, and the job's own counts are written over them
rather than under. Those keys are what makes a half-configured Flex query
visible: a statement
missing its cash section imports half an account and otherwise looks exactly
like a quiet quarter. An import of zero records is the same story in the
small, so it is counted in ``details["records"]`` and said once in the log,
the way ``jobs_fx`` reports ``no_rates`` and ``jobs_prices`` ``no_points``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from sqlite3 import Connection
from typing import Any

from yap.core import ledger
from yap.core.models import JobResult
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import prices as prices_repo
from yap.core.repositories import transactions as transactions_repo
from yap.core.sources.base import BrokerImporter
from yap.core.sync.context import SyncContext
from yap.core.sync.cursors import default_since

# The same redaction the journal applies, imported rather than re-implemented:
# two copies of that regex would eventually disagree about what a secret is.
from yap.core.sync.orchestrator import safe_reason


@contextmanager
def _loud(ctx: SyncContext, job: str, step: str) -> Iterator[None]:
    """Name the failing step in the log, redacted, then let the failure travel.

    Swallowing it into an empty success is the one outcome that must not
    happen: an account that failed to import reads exactly like an account
    with no activity. The exception itself is untouched -- the orchestrator
    classifies it and redacts it again for ``sync_runs``.
    """
    try:
        yield
    except Exception as exc:
        ctx.log.warning("broker %s failed during %s: %s", job, step, safe_reason(exc))
        raise


@dataclass
class BrokerJob:
    """Phase-1 job: pull ledger records (and optional snapshots) from one broker."""

    importer: BrokerImporter
    #: The importer's name, copied once rather than exposed as a property.
    #: ``orchestrator.Job`` declares ``name: str``, a *settable* protocol
    #: member, and a read-only property does not satisfy one -- the registry
    #: would fail to type-check the moment a broker was registered in it. Set
    #: from the importer in ``__post_init__``, so there is still exactly one
    #: definition of a broker job's name and it is the importer's.
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = self.importer.name

    def reported(self) -> dict[str, Any]:
        """A copy of what the importer has recorded so far, or ``{}``.

        A copy, and never an alias: the job's result must not be a window onto
        a dict the importer goes on rewriting. It is asked once per phase,
        because an importer may rebind ``details`` between them.
        """
        return dict(getattr(self.importer, "details", None) or {})

    def cursor(self, conn: Connection) -> str | None:
        """The earliest ``last_date`` across the importer's classes, or ``None``.

        Earliest rather than latest: if one class lags behind, taking the
        latest would silently skip the gap.

        A class that has never been imported at all is the extreme of lagging,
        so it makes the whole cursor ``None`` and the run falls back to
        :func:`default_since`. Skipping it instead -- reading "no rows" as "no
        opinion" -- would hand it the other class's recent date, and the
        history it has never had would never be asked for. That is the same
        silent gap the earliest-wins rule exists to prevent, in its worst form.
        """
        dates: list[str] = []
        for asset_class in self.importer.cursor_classes:
            date = transactions_repo.last_date(conn, asset_class, self.importer.sources)
            if not date:
                return None
            dates.append(date)
        return min(dates) if dates else None

    def explain(self, ctx: SyncContext) -> JobResult:
        """The one thing decided before fetching: ``since``. Nothing is fetched.

        A broker importer has no per-asset plan the way ``fx``/``prices`` do --
        ``fetch()`` is one opaque call per account -- so ``since`` (pure and
        DB-only, via :meth:`cursor`) is the whole plan there is to report.
        """
        with closing(ctx.connect()) as conn:
            since = ctx.since or self.cursor(conn) or default_since(ctx.today)
        return JobResult(
            job=self.name,
            status="planned",
            details={
                "since": since,
                "note": "per-record window is decided by the broker",
            },
        )

    async def run(self, ctx: SyncContext) -> JobResult:
        """Fetch from ``since``, write the records, then write any snapshots.

        Connections are opened per unit of work and never held across an await,
        so the Streamlit reader keeps its WAL while a broker is being polled.
        ``ctx.dry_run`` still fetches -- a dry run rehearses the network path --
        but writes nothing at all; it reads the stored ids instead and reports
        what it *would* have inserted, because a rehearsal that reports nothing
        is the one outcome that teaches the operator nothing.

        The counted keys, since one of the names is used differently elsewhere:
        ``records`` is what the importer returned, ``inserted`` what the ledger
        took, ``skipped`` how many of those records the ledger already held
        under this source (duplicates by ``(source, external_id)`` -- *not*
        ``jobs_prices``'s ``skipped``, which counts assets that needed no
        work), and ``duplicate_in_batch`` how many the importer sent twice
        within the one batch.
        """
        with closing(ctx.connect()) as conn:
            since = ctx.since or self.cursor(conn) or default_since(ctx.today)

        with _loud(ctx, self.name, "fetch"):
            records = await self.importer.fetch(ctx, since)

        # Read only now: ``fetch`` rebinds ``details``, so a reference captured
        # before the await would be the previous run's dict.
        reported = self.reported()
        counted: dict[str, Any] = {"since": since, "records": len(records)}
        rows = 0

        if not records:
            ctx.log.warning("broker %s returned no records since %s", self.name, since)
        elif ctx.dry_run:
            # A read, not a write: the ids already stored under this source are
            # exactly the ones ``upsert_records`` would skip, so the difference
            # is the number a real run would have inserted.
            with closing(ctx.connect()) as conn:
                known = transactions_repo.external_ids(conn, self.name)
            counted["would_insert"] = len(
                {record.external_id for record in records} - known
            )
        else:
            # ``upsert_records`` owns its transaction: the batch lands whole or
            # not at all, and wrapping it in a second one would only nest.
            with closing(ctx.connect()) as conn:
                written = ledger.upsert_records(conn, records, source=self.name)
            counted["inserted"] = written.inserted
            counted["skipped"] = written.skipped_duplicates
            counted["duplicate_in_batch"] = written.duplicate_in_batch
            rows += written.inserted

        updates = getattr(self.importer, "asset_updates", None) or {}
        if updates and not ctx.dry_run:
            # After the records, so an asset a record has just created exists;
            # in one transaction, so a refresh lands whole or not at all.
            with closing(ctx.connect()) as conn, conn:
                for asset_id, fields in updates.items():
                    assets_repo.update_fields(conn, asset_id, **fields)

        snapshots_fn = getattr(self.importer, "snapshots", None)
        if callable(snapshots_fn):
            with _loud(ctx, self.name, "snapshots"):
                points = list(await snapshots_fn(ctx))
            # Asked a second time, and *merged* rather than replaced: an
            # importer that records a wallet reporting nothing does it here,
            # while one that rebinds the dict per phase (as ``IbkrImporter``
            # does) would otherwise lose what the fetch phase found.
            reported.update(self.reported())
            counted["snapshots"] = len(points)
            if points and not ctx.dry_run:
                # A balance read a second time on a day already stored is a
                # *correction*, not a duplicate: without a replace window it
                # would be skipped and the stale value would stand, reported as
                # zero rows written. The window is bounded by the snapshot's own
                # dates -- ``replace_until`` as well as ``replace_from`` -- so
                # replacing today's balance cannot delete any other day's.
                dates = [point.date for point in points]
                with closing(ctx.connect()) as conn:
                    rows += prices_repo.upsert_many(
                        conn,
                        points,
                        replace_from=min(dates),
                        replace_until=max(dates),
                    )

        # The job's own counts are written over the importer's findings, not
        # under them: a future importer key that happened to be called
        # ``records`` must not rewrite what this job measured.
        return JobResult(
            job=self.name,
            status="success",
            rows_written=rows,
            details={**reported, **counted},
        )
