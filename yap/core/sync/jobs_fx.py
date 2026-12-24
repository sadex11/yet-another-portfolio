"""Keeps ``fx_rates`` complete for every currency the portfolio touches.

Quotes are the display currencies plus every currency that appears anywhere in
``assets``, ``transactions`` or ``prices``, minus EUR (the base). That is how
PLN gets maintained for ``PEN.WA`` without anyone configuring it.

One window covers all quotes: the earliest date any of them still needs, to the
last business day. Frankfurter serves it; if Frankfurter raises, the CNB serves
the same window instead. The two are never mixed within a run -- they publish at
different cut-offs, so a day assembled from both would show a phantom
intraday move.

No URL, and no secret, reaches ``details`` or the log: the one message this
module records is the primary's failure, and it goes through the orchestrator's
redaction first, because a query string is where a token would be. ``details``
does echo currency codes that may have come from ``display_currencies``, which
is not a configuration leak: an ISO currency code is public by construction and
already readable in ``fx_rates.quote``. Credentials, paths and URLs are what the
journal must never carry, and none of them are here.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from sqlite3 import Connection

from yap.core.models import BASE_CURRENCY, FxRate, JobResult
from yap.core.repositories import fx as fx_repo
from yap.core.sources.base import FxSource
from yap.core.sources.fx.cnb import CnbSource
from yap.core.sources.fx.frankfurter import FrankfurterSource
from yap.core.sync.context import SyncContext
from yap.core.sync.cursors import Window, plan_window

# The same redaction the journal applies, imported rather than re-implemented:
# two copies of that regex would eventually disagree about what a secret is.
from yap.core.sync.orchestrator import safe_reason

BASE = BASE_CURRENCY

# The repositories own single-table access; this cross-table scan lives here
# rather than forcing a new repository function into the core milestone.
#
# EUR is dropped from the *quotes* only. ``fx_rates`` is EUR-based (its CHECK
# pins ``base = 'EUR'``), so EUR is never a quote and returning it would only
# have every caller subtract it again. The dates are a different question: a
# ledger held entirely in EUR still starts on the day of its first row, and the
# display currencies need rates from that day. Dating only non-EUR rows would
# over-fetch from ``price_history_floor`` -- or, with no floor configured, skip
# the job outright and leave every converted chart empty.
_CURRENCY_DATES_SQL = """
    SELECT currency, MIN(date) AS first_date
      FROM (SELECT currency, date FROM transactions
            UNION ALL
            SELECT currency, date FROM prices)
     WHERE currency IS NOT NULL AND currency <> ''
     GROUP BY currency
"""
_ASSET_CURRENCIES_SQL = """
    SELECT DISTINCT currency FROM assets
     WHERE currency IS NOT NULL AND currency <> '' AND UPPER(currency) <> 'EUR'
"""


@dataclass(frozen=True)
class CurrencyScan:
    """Every non-base currency in the database and the earliest date one carries."""

    quotes: frozenset[str]
    first_date: str | None


def scan_currencies(conn: Connection) -> CurrencyScan:
    """Scan ``assets``, ``transactions`` and ``prices`` for currencies and dates.

    ``first_date`` is the earliest day *any* row carries, EUR rows included: it
    is the day the portfolio's history starts, which is what every quote needs
    covering from. A currency that appears only on an asset row has no date of
    its own and inherits that same day, so its history is already complete when
    the first transaction in it arrives.
    """
    dated = {
        str(row[0]).upper(): str(row[1])
        for row in conn.execute(_CURRENCY_DATES_SQL)
        if row[1] is not None
    }
    quotes = (set(dated) - {BASE}) | {
        str(row[0]).upper() for row in conn.execute(_ASSET_CURRENCIES_SQL)
    }
    first = min(dated.values()) if dated else None
    return CurrencyScan(quotes=frozenset(quotes), first_date=first)


@dataclass(frozen=True)
class _FxPlan:
    """What :meth:`FxJob._plan` decided, before anything is fetched.

    ``skip_reason`` is set only when ``pending`` is (and must be) empty: "no
    quotes" (nothing in scope needs a rate at all) and "no dated rows yet"
    (scope exists but there is no date to start from) are both decided before
    any window is planned, so they carry no ``quotes``/``pending`` of their
    own; "coverage complete" is decided after planning every quote's window,
    so ``quotes`` is populated even though ``pending`` came back empty.
    """

    pending: dict[str, Window]
    quotes: tuple[str, ...] = ()
    skip_reason: str | None = None


@dataclass
class FxJob:
    """Phase-2 job: EUR-base daily rates for every quote currency in use.

    The two sources are frozen dataclasses, which is what lets them stand as
    field defaults here. ``ctx.dry_run`` still fetches -- so a dry run exercises
    the network path it is meant to rehearse -- but writes nothing at all: no
    rate, and (the orchestrator's rule) no ``sync_runs`` row either.
    """

    name: str = "fx"
    primary: FxSource = FrankfurterSource()
    fallback: FxSource | None = CnbSource()

    def _plan(self, ctx: SyncContext) -> _FxPlan:
        """Decide every quote in scope and the window each still needs.

        Pure and DB-only: no network, so both ``run`` and ``explain`` build on
        it, and ``explain`` can stop exactly here.

        The start is ``--since`` when the operator gave one, otherwise the
        first dated row clamped up to ``price_history_floor``; the end is the
        last business day, which is the window ``plan_window`` actually
        planned.
        """
        #: ``price_history_floor`` is optional; ``None`` means "no floor".
        floor = ctx.config.sync.price_history_floor
        with closing(ctx.connect()) as conn:
            scan = scan_currencies(conn)
            quotes = {
                quote.upper()
                for quote in (*ctx.config.sync.display_currencies, *scan.quotes)
            } - {BASE}
            if not quotes:
                return _FxPlan(pending={}, skip_reason="no quotes")

            wanted_start = ctx.since or scan.first_date or floor
            if wanted_start is None:
                return _FxPlan(pending={}, skip_reason="no dated rows yet")
            # ``--since`` is an instruction, not a suggestion: the floor bounds
            # the date this job derives on its own, never one an operator typed.
            if ctx.since or not floor:
                first_needed = wanted_start
            else:
                first_needed = max(wanted_start, floor)
            pending: dict[str, Window] = {}
            for quote in sorted(quotes):
                window = plan_window(
                    fx_repo.coverage(conn, quote),
                    first_needed=first_needed,
                    today=ctx.today,
                )
                if window is not None:
                    pending[quote] = window

        sorted_quotes = tuple(sorted(quotes))
        reason = None if pending else "coverage complete"
        return _FxPlan(pending=pending, quotes=sorted_quotes, skip_reason=reason)

    def explain(self, ctx: SyncContext) -> JobResult:
        """What :meth:`run` would fetch, decided and reported, nothing fetched."""
        plan = self._plan(ctx)
        if plan.skip_reason is not None:
            details: dict[str, object] = {"reason": plan.skip_reason}
            if plan.quotes:
                details["quotes"] = list(plan.quotes)
            return JobResult(job=self.name, status="planned", details=details)
        start = min(window.start for window in plan.pending.values())
        end = max(window.end for window in plan.pending.values())
        return JobResult(
            job=self.name,
            status="planned",
            details={"quotes": sorted(plan.pending), "start": start, "end": end},
        )

    async def run(self, ctx: SyncContext) -> JobResult:
        """Fetch and store one window covering every quote that still needs one.

        A window nobody needs is a ``skipped`` result, never a silent success:
        the orchestrator writes that verdict into ``sync_runs``. A primary that
        raises is replaced by the fallback for the whole window; if the fallback
        raises too, the exception travels on and the orchestrator classifies it.
        """
        plan = self._plan(ctx)
        if plan.skip_reason == "no quotes":
            return JobResult(
                job=self.name, status="skipped", details={"reason": "no quotes"}
            )
        if plan.skip_reason == "no dated rows yet":
            return JobResult(
                job=self.name,
                status="skipped",
                details={"reason": "no dated rows yet"},
            )
        if not plan.pending:
            return JobResult(
                job=self.name,
                status="skipped",
                details={"reason": "coverage complete", "quotes": list(plan.quotes)},
            )

        wanted = sorted(plan.pending)
        start = min(window.start for window in plan.pending.values())
        # Every window ends on the same last business day; ``plan_window`` owns
        # that date, and the one recorded is the one actually asked for.
        end = max(window.end for window in plan.pending.values())
        details: dict[str, object] = {"quotes": wanted, "start": start, "end": end}

        rates, used, primary_error = await self._fetch(wanted, start, end, ctx)
        details["source"] = used
        details["rates"] = len(rates)
        if primary_error is not None:
            details["primary_error"] = primary_error

        # A source that quietly stops serving a currency answers 200 with
        # nothing in it, which would otherwise look exactly like a served
        # window. Name the quotes that came back empty, in the journal and once
        # in the log, so the silence is visible.
        served = {rate.quote for rate in rates}
        unserved = [quote for quote in wanted if quote not in served]
        if unserved:
            details["no_rates"] = unserved
            ctx.log.warning(
                "fx source %s returned no rates for %s in %s..%s",
                used,
                ", ".join(unserved),
                start,
                end,
            )

        if ctx.dry_run or not rates:
            return JobResult(
                job=self.name, status="success", rows_written=0, details=details
            )

        # One call, one transaction: the whole window lands or none of it does.
        with closing(ctx.connect()) as conn:
            written = fx_repo.upsert_many(conn, rates)
        return JobResult(
            job=self.name, status="success", rows_written=written, details=details
        )

    async def _fetch(
        self, quotes: Sequence[str], start: str, end: str, ctx: SyncContext
    ) -> tuple[list[FxRate], str, str | None]:
        """The window from the primary, or the same window from the fallback."""
        try:
            rates = await self.primary.range(BASE, quotes, start, end, ctx)
            return list(rates), self.primary.name, None
        except Exception as exc:  # noqa: BLE001 - falling back is the point
            if self.fallback is None:
                raise
            reason = safe_reason(exc)
            ctx.log.warning(
                "fx primary %s failed (%s); falling back to %s",
                self.primary.name,
                reason,
                self.fallback.name,
            )
            fallback_rates = await self.fallback.range(BASE, quotes, start, end, ctx)
            return list(fallback_rates), self.fallback.name, reason
