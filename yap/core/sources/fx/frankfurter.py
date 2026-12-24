"""ECB daily reference rates via Frankfurter (https://api.frankfurter.dev).

One range request returns every publication day in the window, so a full
backfill since 1999 is a handful of calls rather than thousands. Windows are
cut on calendar-year boundaries: the API caps a range request at roughly a
year and calendar years make the requests deterministic and cacheable.

Weekends and TARGET holidays are absent from the response by design; the
metrics layer forward-fills.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from yap.core.models import FxRate
from yap.core.sources.base import Fetch, SourceCtx

BASE_URL = "https://api.frankfurter.dev/v1"
SOURCE_NAME = "frankfurter"


def parse_range(payload: Mapping[str, Any], base: str) -> list[FxRate]:
    """Flatten ``{"rates": {date: {quote: rate}}}`` into sorted :class:`FxRate` rows."""
    rates: list[FxRate] = []
    for day, quotes in sorted((payload.get("rates") or {}).items()):
        for quote, raw in sorted(quotes.items()):
            if raw is None:
                continue
            value = float(raw)
            if value <= 0:
                continue
            rates.append(
                FxRate(
                    date=str(day),
                    base=base,
                    quote=str(quote).upper(),
                    rate=value,
                    source=SOURCE_NAME,
                )
            )
    return rates


def chunk_years(start: str, end: str) -> list[tuple[str, str]]:
    """Split ``[start, end]`` into calendar-year windows (each at most one year)."""
    cursor = date.fromisoformat(start)
    stop = date.fromisoformat(end)
    chunks: list[tuple[str, str]] = []
    while cursor <= stop:
        year_end = min(date(cursor.year, 12, 31), stop)
        chunks.append((cursor.isoformat(), year_end.isoformat()))
        cursor = year_end + timedelta(days=1)
    return chunks


@dataclass(frozen=True)
class FrankfurterSource:
    """Primary FX source. ``fetch`` is injectable; otherwise ``ctx.fetch`` is used.

    Frozen (and so hashable) because the source is stateless: the sync jobs hold
    one as a dataclass field default, which bans a mutable default.
    """

    #: Not a dataclass field: the job name is fixed, and an unannotated class
    #: attribute is what keeps the frozen class assignable to ``FxSource``.
    name = SOURCE_NAME

    fetch: Fetch | None = None

    async def range(
        self, base: str, quotes: Sequence[str], start: str, end: str, ctx: SourceCtx
    ) -> list[FxRate]:
        base = base.upper()
        wanted = sorted({q.upper() for q in quotes if q.upper() != base})
        if not wanted:
            return []
        fetch = self.fetch if self.fetch is not None else ctx.fetch
        params = {"base": base, "symbols": ",".join(wanted)}
        rates: list[FxRate] = []
        for chunk_start, chunk_end in chunk_years(start, end):
            url = f"{BASE_URL}/{chunk_start}..{chunk_end}"
            async with ctx.limits.sem(SOURCE_NAME):
                body = await fetch(ctx.session, "GET", url, params=params)
            rates.extend(parse_range(json.loads(body), base))
        return rates
