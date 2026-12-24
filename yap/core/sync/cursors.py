"""What still needs fetching, decided from stored coverage rather than a calendar.

The module this replaces (``structure/utils/import_log.py``) logged "imported
today, skip" after the first success, so a failed import was retried only the
next day. Here the question is always the same: does the stored range cover
what the transactions need, up to the last business day? A failure leaves the
gap, and the next run plans the same window again -- retries are free and
automatic, and nothing ever records "done for today".

The honest limit of this gating is that :class:`~yap.core.models.Coverage`
carries only the first and last stored day. A hole in the *middle* of a range
-- a provider that returned nothing for one week of 2024 -- looks exactly like
complete coverage here and is not detected. Closing such a hole needs an
explicit re-fetch (a ``--since`` run), not this module.

Pure by design: no network, no clock (``today`` is always passed in), no
logging. The caller decides what ``first_needed`` is -- the date of an asset's
first transaction, or the earliest date any row in a currency needs -- and the
caller records the skip in ``sync_runs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from yap.core.metrics import trading_calendar
from yap.core.models import Coverage

#: How far back a broker importer looks when nothing has ever been imported.
DEFAULT_SINCE_DAYS = 365


def last_business_day(today: str) -> str:
    """``today`` itself on a weekday, otherwise the preceding Friday.

    An ISO-string face on :func:`yap.core.metrics.trading_calendar.
    last_business_day`, which is the day a *sync* measures coverage against;
    ``previous_business_day`` is the reader-side one and is wrong here.

    Public holidays are not modelled: a missing holiday close simply leaves
    coverage one day short and the next run asks for it again, which costs one
    cheap request and never produces a wrong number.
    """
    return trading_calendar.last_business_day(date.fromisoformat(today)).isoformat()


def default_since(today: str, *, days: int = DEFAULT_SINCE_DAYS) -> str:
    """The fallback broker cursor when the ledger holds nothing yet."""
    return (date.fromisoformat(today) - timedelta(days=days)).isoformat()


def needs_backfill(coverage: Coverage, first_needed: str) -> bool:
    """True when history is missing *before* the stored range."""
    return coverage.first is None or coverage.first > first_needed


def needs_incremental(coverage: Coverage, today: str) -> bool:
    """True when the stored range stops before the last business day."""
    return coverage.last is None or coverage.last < last_business_day(today)


@dataclass(frozen=True)
class Window:
    """A fetch window. ``replace_from`` is passed to ``prices.upsert_many``."""

    start: str
    end: str
    replace_from: str | None


def plan_window(coverage: Coverage, *, first_needed: str, today: str) -> Window | None:
    """The window to fetch, or ``None`` when coverage is already complete.

    ``None`` is the *skip decision*, not a silent no-op: the job layer turns it
    into a ``skipped`` row in ``sync_runs``, with zero network calls made. It
    is returned in two cases: coverage is already complete, or nothing is
    fetchable yet because the window would start after it ends -- a first
    transaction dated today-on-a-weekend, or dated in the future by a manual
    entry or a settlement date running ahead of today. That range is left
    unfetched rather than clamped: a clamped window would claim to cover a day
    the asset does not have.

    A backfill re-fetches the whole range and replaces it, because a source
    that gained or corrected older points should win over what we stored. An
    incremental top-up starts at the last stored day (not the day after) so a
    provisional close gets overwritten by the settled one. Both end on the last
    business day rather than on ``today``, so a weekend run asks for Friday's
    close instead of a day the markets were shut.
    """
    end = last_business_day(today)
    if needs_backfill(coverage, first_needed):
        start = first_needed
    elif needs_incremental(coverage, today):
        start = coverage.last or first_needed
    else:
        return None
    if start > end:
        return None
    return Window(start=start, end=end, replace_from=start)
