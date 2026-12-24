"""Fills ``prices`` for every priced asset, one window per asset.

The window starts at the asset's first transaction (never before the
configured history floor) and ends on the last business day. A gap before the
stored range means a full re-fetch that replaces it; otherwise the job tops up
from the last stored day. Coverage that already reaches the last business day
costs no requests at all -- :mod:`yap.core.sync.cursors` decides that,
and its ``None`` is the skip.

Every fetch also reaches back to the first stored day, so the history we hold
is compared against the source's on each run. Sources quote split-adjusted
history: after a 1:80 split every past close comes back divided by 80, and a
store that only tops up its tail ends up half in old units and half in new.
When the stored overlap disagrees by one consistent factor
(:func:`~yap.core.metrics.splits.detect_rescale`) and that factor is a
split ratio, the whole stored history is replaced with the source's and the
split is recorded in ``splits`` so the ledger's quantities follow. A factor
that is no split ratio is only reported. Either way ``details["rescaled"]``
says what happened. Otherwise only the planned window is written, as before:
an old close the source quietly revised is left alone.

Failures are per-asset by design: these are unofficial endpoints, and one dead
ISIN must not cost the run every other price. A source that raises -- including
the :exc:`ValueError` the yfinance adapter raises when a quote carries no
currency -- lands in ``details["failures"]`` under :func:`asset_key` and the
other assets are fetched and written regardless. The job itself is ``failed``
only when *every* asset it attempted failed -- counted as verdicts, never
measured by the size of ``details["failures"]``, which is a dict and could
merge two entries -- and a run with no candidates at all is ``skipped``, never
a silent success.

Two things that look like success and are not, and are therefore recorded:
a window that came back empty (``details["no_points"]`` -- an API that quietly
stops answering), and a live top-up that raised after the history had already
been fetched (``details["latest_failures"]`` -- the history is still written,
and the tail gap it leaves is simply planned again next run). All three keys
are omitted when they are empty, as ``jobs_fx`` omits ``no_rates``.

A database error is *not* isolated per asset: it is the run failing, not the
asset, and the orchestrator classifies it (a locked database has its own exit
code). Nothing from the configuration, and no URL, reaches ``details`` or the
log: every reason goes through the orchestrator's redaction first, because a
query string is where a token would be.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from sqlite3 import Connection

from yap.core.db.connection import transaction as write_transaction
from yap.core.metrics.splits import Rescale, detect_rescale
from yap.core.models import Asset, JobResult, PricePoint
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import prices as prices_repo
from yap.core.repositories import splits as splits_repo
from yap.core.sources.base import PriceSource
from yap.core.sources.prices.registry import source_for
from yap.core.sync.context import SyncContext
from yap.core.sync.cursors import Window, last_business_day, plan_window

# The same redaction the journal applies, imported rather than re-implemented:
# two copies of that regex would eventually disagree about what a secret is.
from yap.core.sync.orchestrator import safe_reason

_FIRST_TX_SQL = "SELECT MIN(date) FROM transactions WHERE asset_id = ?"
#: A recorded split this close to a detected ex-date is taken to be that split.
SPLIT_MATCH_DAYS = 10
#: What a split the job recorded on its own is stored under.
DETECTED_SOURCE_PREFIX = "detected:"


def asset_key(asset: Asset) -> str:
    """``asset_class:identifier`` -- the identity the schema actually enforces.

    ``assets`` is unique on ``(asset_class, identifier)``, not on the
    identifier alone: an ETF and a fund may both be called ``DUP``. A details
    dict keyed by the bare identifier would collapse the two into one entry and
    lose one of the reasons, so every per-asset key here carries the class.
    """
    return f"{asset.asset_class.value}:{asset.identifier}"


def first_transaction_date(conn: Connection, asset_id: int) -> str | None:
    """The day this asset was first bought, or ``None`` when it has no ledger.

    That day is where its price history has to start: earlier closes value
    nothing. The cross-table read lives here rather than in the prices
    repository, which owns one table.
    """
    row = conn.execute(_FIRST_TX_SQL, (asset_id,)).fetchone()
    return str(row[0]) if row and row[0] is not None else None


@dataclass(frozen=True)
class _Plan:
    """One asset, the adapter that prices it, and the window it still needs.

    ``stored_from`` is the first day already stored, when it is earlier than
    the window: the fetch starts there instead, so the overlap can be checked
    for a rescale, but only the window is written unless one is found.
    """

    asset: Asset
    source: PriceSource
    window: Window
    stored_from: str | None = None

    @property
    def fetch_start(self) -> str:
        """Where the history request starts: the stored history, or the window."""
        if self.stored_from is not None and self.stored_from < self.window.start:
            return self.stored_from
        return self.window.start


@dataclass(frozen=True)
class _PricesPlan:
    """What :meth:`PricesJob._plan` decided, before anything is fetched.

    ``skipped`` and ``unpriced`` name the asset (via :func:`asset_key`) rather
    than only counting it -- ``skipped`` also carries why, since the two ways
    an in-scope, priced asset can need nothing are different facts an operator
    would want told apart ("never bought" vs. "already up to date").
    """

    plans: list[_Plan]
    unpriced: tuple[str, ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()

    @property
    def details(self) -> dict[str, object]:
        """The counts ``run()`` has always reported -- unchanged by naming."""
        return {
            "assets": len(self.plans),
            "skipped": len(self.skipped),
            "unpriced": len(self.unpriced),
        }


@dataclass(frozen=True)
class _Fetched:
    """What one asset's fetch produced, with the top-up's failure kept apart.

    A ``latest()`` that raised must not cost the history fetched just before
    it, so the reason travels beside the points instead of as an exception.
    """

    points: list[PricePoint]
    latest_error: str | None = None


@dataclass
class PricesJob:
    """Phase-2 job: daily closes for every asset that has a price source.

    ``resolve`` is the registry by default and a stub in tests; it is the only
    thing that decides which adapter an asset gets, so a job instance never
    needs to know the registry exists.
    """

    name: str = "prices"
    resolve: Callable[[Asset], PriceSource | None] = field(default=source_for)

    async def run(self, ctx: SyncContext) -> JobResult:
        """Plan a window per asset, fetch them concurrently, write what came back.

        The planning pass holds a connection; the fetches do not (nothing is
        held across an await, so the Streamlit reader keeps its WAL). The write
        pass reopens one connection for all of them, and is skipped entirely on
        a dry run -- which still fetches, so the network path is rehearsed.
        """
        planned = self._plan(ctx)
        plans = planned.plans
        details = planned.details
        if not plans:
            details["reason"] = "nothing to fetch"
            return JobResult(job=self.name, status="skipped", details=details)

        fetched = await asyncio.gather(
            *(self._fetch_one(plan, ctx) for plan in plans), return_exceptions=True
        )

        failures: dict[str, str] = {}
        latest_failures: dict[str, str] = {}
        no_points: list[str] = []
        pending: list[tuple[_Plan, list[PricePoint]]] = []
        # Counted, not measured from ``failures``: two assets can share a key
        # only if the schema let them, but counting the verdicts is what makes
        # the status independent of how the details happen to be keyed.
        failed = 0
        for plan, outcome in zip(plans, fetched, strict=True):
            key = asset_key(plan.asset)
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    # Cancellation and interrupts mean the process is going
                    # away; they travel on, exactly as in the orchestrator.
                    raise outcome
                failed += 1
                failures[key] = safe_reason(outcome)
                ctx.log.warning("prices failed for %s: %s", key, failures[key])
                continue
            if outcome.latest_error is not None:
                latest_failures[key] = outcome.latest_error
                ctx.log.warning(
                    "prices top-up failed for %s: %s", key, outcome.latest_error
                )
            if not outcome.points:
                no_points.append(key)
                ctx.log.warning(
                    "prices source %s returned nothing for %s in %s..%s",
                    plan.source.name,
                    key,
                    plan.window.start,
                    plan.window.end,
                )
                continue
            pending.append((plan, outcome.points))

        written = 0
        rescaled: dict[str, dict[str, object]] = {}
        if pending:
            with closing(ctx.connect()) as conn:
                for plan, points in pending:
                    key = asset_key(plan.asset)
                    rescale = _rescale(conn, plan.asset, points)
                    if rescale is not None:
                        rescaled[key] = _describe(rescale)
                    if ctx.dry_run:
                        continue
                    # One call per asset, so each window lands whole or not
                    # at all.
                    count, split_note = _write(conn, plan, points, rescale)
                    written += count
                    if split_note is not None:
                        rescaled[key]["split"] = split_note
        for key, info in rescaled.items():
            ctx.log.warning("prices for %s were rescaled by the source: %s", key, info)

        # Omitted when empty, as ``jobs_fx`` omits ``no_rates``: a details dict
        # carries what happened, not a row of zeroes for what did not.
        if failures:
            details["failures"] = failures
        if no_points:
            details["no_points"] = no_points
        if latest_failures:
            details["latest_failures"] = latest_failures
        if rescaled:
            details["rescaled"] = rescaled
        status = "failed" if failed == len(plans) else "success"
        return JobResult(
            job=self.name, status=status, rows_written=written, details=details
        )

    def _plan(self, ctx: SyncContext) -> _PricesPlan:
        """Decide what each in-scope asset needs, without fetching anything.

        Pure and DB-only: no network, so both ``run`` and ``explain`` build on
        it, and ``explain`` can stop exactly here.

        An asset is named ``unpriced`` when no adapter prices it (a bond, a
        snapshot fund), and named ``skipped`` -- with why -- when it has
        nothing to fetch: no date to start from at all, or coverage already
        complete.
        """
        floor = ctx.config.sync.price_history_floor
        plans: list[_Plan] = []
        unpriced: list[str] = []
        skipped: list[tuple[str, str]] = []

        with closing(ctx.connect()) as conn:
            for asset in assets_repo.list_assets(conn):
                if not ctx.wants_asset(asset.identifier):
                    continue
                source = self.resolve(asset)
                if source is None:
                    unpriced.append(asset_key(asset))
                    continue
                wanted_start = ctx.since or first_transaction_date(conn, asset.id)
                wanted_start = wanted_start or floor
                if wanted_start is None:
                    # nothing bought yet and no floor configured
                    skipped.append(
                        (
                            asset_key(asset),
                            "no transactions yet and no price history floor "
                            "configured",
                        )
                    )
                    continue
                # ``--since`` is an instruction, not a suggestion: the floor
                # bounds the date this job derives on its own -- the asset's
                # first transaction -- never one an operator typed.
                if ctx.since or not floor:
                    first_needed = wanted_start
                else:
                    first_needed = max(wanted_start, floor)
                coverage = prices_repo.coverage(conn, asset.id)
                window = plan_window(
                    coverage,
                    first_needed=first_needed,
                    today=ctx.today,
                )
                if window is None:
                    skipped.append((asset_key(asset), "coverage already up to date"))
                    continue
                plans.append(
                    _Plan(
                        asset=asset,
                        source=source,
                        window=window,
                        stored_from=coverage.first,
                    )
                )

        return _PricesPlan(
            plans=plans, unpriced=tuple(unpriced), skipped=tuple(skipped)
        )

    def explain(self, ctx: SyncContext) -> JobResult:
        """What :meth:`run` would fetch, decided and reported, nothing fetched."""
        planned = self._plan(ctx)
        details = planned.details
        if planned.plans:
            details["planned"] = {
                asset_key(plan.asset): {
                    "start": plan.window.start,
                    "end": plan.window.end,
                    "verify_from": plan.fetch_start,
                }
                for plan in planned.plans
            }
        if planned.unpriced:
            details["unpriced_assets"] = {
                key: "no price source configured" for key in planned.unpriced
            }
        if planned.skipped:
            details["skipped_assets"] = dict(planned.skipped)
        return JobResult(job=self.name, status="planned", details=details)

    async def _fetch_one(self, plan: _Plan, ctx: SyncContext) -> _Fetched:
        """The window, plus the live quote when the window stops short of today.

        ``latest()`` is what makes justETF's ``/quote`` useful: the history page
        lags by a day, so the last business day is asked for separately. A
        source without a live endpoint returns ``None`` and costs nothing.
        """
        points = list(
            await plan.source.history(
                plan.asset, plan.fetch_start, plan.window.end, ctx
            )
        )
        newest = max((point.date for point in points), default=None)
        if newest is not None and newest >= last_business_day(ctx.today):
            return _Fetched(points)
        try:
            live = await plan.source.latest(plan.asset, ctx)
        except Exception as exc:  # noqa: BLE001 - the history still stands
            return _Fetched(points, safe_reason(exc))
        if live is not None and (newest is None or live.date > newest):
            points.append(live)
        return _Fetched(points)


def _rescale(
    conn: Connection, asset: Asset, points: list[PricePoint]
) -> Rescale | None:
    """Whether ``points`` rescale the history already stored for ``asset``."""
    stored = prices_repo.fetch(conn, asset_ids=[asset.id])
    if stored.empty:
        return None
    return detect_rescale(
        dict(
            zip(
                stored["date"].astype(str).tolist(),
                stored["close"].astype(float).tolist(),
                strict=True,
            )
        ),
        {point.date: point.close for point in points},
    )


def _describe(rescale: Rescale) -> dict[str, object]:
    return {
        "factor": round(rescale.factor, 4),
        "ratio": rescale.ratio,
        "ex_date": rescale.ex_date,
        "days": rescale.days,
    }


def _write(
    conn: Connection, plan: _Plan, points: list[PricePoint], rescale: Rescale | None
) -> tuple[int, str | None]:
    """Write one asset's points; on a split, its whole history and the split.

    Returns rows written and, on a rescale, what became of it. The history and
    the split it implies share one transaction. A rescale whose factor is no
    split ratio -- a dividend adjustment, a provider revising a stretch of
    days -- is only reported: replacing history nobody can explain would
    quietly move past values.
    """
    if rescale is None or rescale.ratio is None:
        # Only the planned window: the reach-back was for checking, and an
        # old close the source revised must not be rewritten behind our back.
        # ``replace_from`` is the planned start, which is what makes a
        # corrected backfill overwrite what was stored.
        window = [point for point in points if point.date >= plan.window.start]
        written = prices_repo.upsert_many(
            conn, window, replace_from=plan.window.replace_from
        )
        if rescale is None:
            return written, None
        return written, (
            "not a split ratio; history left as stored -- "
            "add the split with `split add` if it was one"
        )
    with write_transaction(conn) as active:
        written = prices_repo.upsert_many(
            active, points, replace_from=plan.fetch_start, in_transaction=True
        )
        return written, _record_split(active, plan, rescale, rescale.ratio)


def _record_split(conn: Connection, plan: _Plan, rescale: Rescale, ratio: float) -> str:
    """Store the split a rescale implies, unless one is already recorded near it."""
    ex_day = date.fromisoformat(rescale.ex_date)
    known = splits_repo.fetch(conn, asset_ids=[plan.asset.id])
    for stored_day in known["date"].astype(str).tolist():
        if abs((date.fromisoformat(stored_day) - ex_day).days) <= SPLIT_MATCH_DAYS:
            return f"already recorded on {stored_day}"
    splits_repo.add(
        conn,
        splits_repo.Split(
            asset_id=plan.asset.id,
            date=rescale.ex_date,
            ratio=ratio,
            source=f"{DETECTED_SOURCE_PREFIX}{plan.source.name}",
            note=f"history rescaled by {rescale.factor:.4f} over {rescale.days} days",
        ),
        in_transaction=True,
    )
    return f"recorded {ratio:g} on {rescale.ex_date}"
