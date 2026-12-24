"""Daily ETF closes from justETF's chart API.

``valuesType=MARKET_VALUE`` returns *absolute* prices in the requested
currency for every day in ``[dateFrom, dateTo]``, going back to the fund's
inception. The module this replaces asked for ``RELATIVE_CHANGE`` and then
rebuilt prices from percentages against the latest quote; that arithmetic is
deliberately not ported.

The endpoint is unofficial. Every failure is per-asset and lands in
``sync_runs.details.failures`` rather than aborting the prices job, so a
payload that no longer carries a ``series`` list is a loud :exc:`ValueError`
the job layer classifies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from yap.core.models import Asset, PricePoint
from yap.core.sources.base import Fetch, SourceCtx

PERF_URL_TEMPLATE = "https://www.justetf.com/api/etfs/{isin}/performance-chart"
QUOTE_URL_TEMPLATE = "https://www.justetf.com/api/etfs/{isin}/quote"
SOURCE_NAME = "justetf"
#: We always request EUR; FX to the display currency happens at read time.
QUOTE_CURRENCY = "EUR"


def justetf_isin(asset: Asset) -> str:
    """The ISIN justETF is keyed by. ``source_ref`` is the manual override."""
    isin = asset.isin or asset.source_ref
    if not isin:
        raise ValueError(
            f"asset {asset.identifier!r} needs an ISIN to be priced by justETF"
        )
    return isin


def parse_performance_chart(payload: Mapping[str, Any]) -> list[tuple[str, float]]:
    """``series`` is a flat list of ``{"date", "value": {"raw"}}`` entries.

    Entries without a date or without a numeric ``raw`` value are skipped: the
    endpoint occasionally pads the window with placeholder days.
    """
    points: list[tuple[str, float]] = []
    for entry in payload.get("series") or []:
        day = entry.get("date")
        raw = (entry.get("value") or {}).get("raw")
        if not day or raw is None:
            continue
        try:
            close = float(raw)
        except (TypeError, ValueError):
            continue
        points.append((str(day), close))
    points.sort(key=lambda point: point[0])
    return points


def parse_quote(payload: Mapping[str, Any]) -> tuple[str, float] | None:
    """``(date, price)`` of the live quote, or ``None`` when the payload is short."""
    day = payload.get("latestQuoteDate")
    raw = (payload.get("latestQuote") or {}).get("raw")
    if not day or raw is None:
        return None
    try:
        return str(day), float(raw)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class JustEtfSource:
    """ETF prices by ISIN, always quoted in EUR.

    Frozen (and so hashable) because the source is stateless: the sync jobs
    hold one as a dataclass field default, which bans a mutable default.
    """

    #: Not a dataclass field: the source name is fixed, and an unannotated
    #: class attribute is what keeps the frozen class assignable to
    #: ``PriceSource``.
    name = SOURCE_NAME

    fetch: Fetch | None = None

    async def history(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        fetch = self.fetch if self.fetch is not None else ctx.fetch
        isin = justetf_isin(asset)
        url = PERF_URL_TEMPLATE.format(isin=isin)
        params = {
            "locale": "en",
            "currency": QUOTE_CURRENCY,
            "valuesType": "MARKET_VALUE",
            "reduceData": "false",
            "includeDividends": "false",
            "dateFrom": start,
            "dateTo": end,
        }
        async with ctx.limits.sem(SOURCE_NAME):
            body = await fetch(ctx.session, "GET", url, params=params)
        payload = json.loads(body)
        if not isinstance(payload.get("series"), list):
            raise ValueError(f"justETF returned no price series for {isin}")
        return [
            PricePoint(
                asset_id=asset.id,
                date=day,
                close=close,
                currency=QUOTE_CURRENCY,
                source=SOURCE_NAME,
            )
            for day, close in parse_performance_chart(payload)
            if start <= day <= end
        ]

    async def latest(self, asset: Asset, ctx: SourceCtx) -> PricePoint | None:
        fetch = self.fetch if self.fetch is not None else ctx.fetch
        url = QUOTE_URL_TEMPLATE.format(isin=justetf_isin(asset))
        async with ctx.limits.sem(SOURCE_NAME):
            body = await fetch(
                ctx.session,
                "GET",
                url,
                params={"locale": "en", "currency": QUOTE_CURRENCY},
            )
        quote = parse_quote(json.loads(body))
        if quote is None:
            return None
        day, close = quote
        return PricePoint(
            asset_id=asset.id,
            date=day,
            close=close,
            currency=QUOTE_CURRENCY,
            source=SOURCE_NAME,
        )
