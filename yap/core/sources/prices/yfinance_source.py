"""Stock and crypto closes from yfinance.

yfinance is synchronous and chatty, so it runs on a worker thread behind the
``yfinance`` semaphore. The blocking call is a module-level function injected
as ``history_fn``: tests substitute a plain callable and never import
yfinance. ``import yfinance`` itself lives *inside*
:func:`fetch_history_sync`, which keeps importing this module cheap and keeps
the test suite's network guard meaningful.

Two quirks are handled here and nowhere else:

* ``Ticker.history(end=…)`` is *exclusive*, so the adapter adds a day;
* some LSE tickers are quoted in pence (``fast_info["currency"] == "GBp"``),
  which becomes ``GBP`` with prices divided by 100.

``assets.currency`` is the *quote* currency, and a wrong value silently
misvalues the position, so a disagreement is logged as a warning. The source's
own currency wins: the asset row is the thing that is wrong. A *missing* quote
currency is not a disagreement but an unanswerable question, and raises.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

from yap.core.models import Asset, PricePoint
from yap.core.sources.base import SourceCtx

SOURCE_NAME = "yfinance"
#: ``(symbol, start, end_exclusive) -> (rows, quote_currency)``
HistoryFn = Callable[[str, str, str], tuple[list[tuple[str, float]], str]]
#: Calendar window :meth:`YFinanceSource.latest` asks for, so a long weekend
#: or a public holiday still yields a quote.
LATEST_LOOKBACK_DAYS = 7

LOG = logging.getLogger(__name__)


def normalize_currency(raw: str) -> tuple[str, float]:
    """``("GBP", 100.0)`` for pence quotes, ``(CODE, 1.0)`` otherwise.

    The divisor is what prices are divided by, so the returned code is always
    the currency the resulting numbers are actually in. A pure mapping: a
    missing code is rejected by :func:`require_quote_currency` instead, so the
    check happens once, at the boundary, where the symbol is in hand.
    """
    if raw == "GBp":
        return "GBP", 100.0
    return raw.upper(), 1.0


def require_quote_currency(symbol: str, raw: str | None) -> str:
    """``raw`` stripped, or a :exc:`ValueError` naming ``symbol``.

    ``fast_info["currency"]`` is occasionally ``None``. Letting that through
    would write an empty ``prices.currency``, silently disable the mismatch
    warning below and only resurface much later as a missing FX rate, so the
    asset fails loudly here and the job layer records it in
    ``sync_runs.details.failures`` like any other per-asset failure.
    """
    currency = (raw or "").strip()
    if not currency:
        raise ValueError(f"yfinance returned no quote currency for {symbol}")
    return currency


def yfinance_symbol(asset: Asset) -> str:
    """``source_ref`` is the yfinance symbol when the identifier is not.

    Crypto is the usual case: the asset is ``BTC`` and yfinance wants
    ``BTC-USD``.
    """
    return asset.source_ref or asset.identifier


def fetch_history_sync(
    symbol: str, start: str, end_exclusive: str
) -> tuple[list[tuple[str, float]], str]:
    """The blocking yfinance call. Never invoked from tests.

    The frame's index is timezone-aware (``datetime64[ns, Europe/Berlin]`` for
    a Xetra listing), so each stamp is reduced with ``.date().isoformat()``
    rather than stripped with ``tz_localize(None)``, which raises on an aware
    index.

    Gaps inside the window are carried forward from the previous close, which
    is what a non-trading day is worth; a leading NaN has nothing to carry and
    is dropped rather than guessed. Carrying a stale close forward is still an
    invented row for that date -- it is the convention the rest of the pricing
    code assumes, not a claim that no value was manufactured.
    """
    import yfinance as yf  # type: ignore[import-untyped]  # no py.typed marker

    ticker = yf.Ticker(symbol)
    frame = ticker.history(start=start, end=end_exclusive, auto_adjust=False)
    rows: list[tuple[str, float]] = []
    if not frame.empty and "Close" in frame.columns:
        for stamp, close in frame["Close"].ffill().items():
            if close is None or close != close:  # NaN
                continue
            rows.append((stamp.date().isoformat(), float(close)))
    return rows, require_quote_currency(symbol, ticker.fast_info["currency"])


def _plus_one_day(day: str) -> str:
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


@dataclass(frozen=True)
class YFinanceSource:
    """Prices for anything with a yfinance symbol.

    Frozen (and so hashable) because the source is stateless: the sync jobs
    hold one as a dataclass field default, which bans a mutable default. A
    plain function is hashable, so ``history_fn`` may default to one.
    """

    #: Not a dataclass field: the source name is fixed, and an unannotated
    #: class attribute is what keeps the frozen class assignable to
    #: ``PriceSource``.
    name = SOURCE_NAME

    history_fn: HistoryFn = fetch_history_sync

    async def _rows(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        symbol = yfinance_symbol(asset)
        async with ctx.limits.sem(SOURCE_NAME):
            rows, raw_currency = await asyncio.to_thread(
                self.history_fn, symbol, start, _plus_one_day(end)
            )
        if not rows:
            return []
        # Re-checked here, not just in ``fetch_history_sync``: the contract
        # holds for whatever ``history_fn`` was injected.
        currency, divisor = normalize_currency(
            require_quote_currency(symbol, raw_currency)
        )
        if asset.currency and currency != asset.currency.upper():
            LOG.warning(
                "quote currency mismatch for %s (yfinance symbol %s): "
                "assets.currency says %s, yfinance quotes %s -- the quote wins",
                asset.identifier,
                symbol,
                asset.currency.upper(),
                currency,
            )
        return sorted(
            (
                PricePoint(
                    asset_id=asset.id,
                    date=day,
                    close=close / divisor,
                    currency=currency,
                    source=SOURCE_NAME,
                )
                for day, close in rows
                if start <= day <= end
            ),
            key=lambda point: point.date,
        )

    async def history(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        """Closes for every trading day in ``[start, end]``, inclusive, by date.

        Raises :exc:`ValueError` when the source reports no quote currency.
        An empty list, by contrast, is a valid answer -- a delisted or brand-new symbol has
        no closes -- and the job layer, not the adapter, decides whether a
        zero-point asset is worth reporting.
        """
        return await self._rows(asset, start, end, ctx)

    async def latest(self, asset: Asset, ctx: SourceCtx) -> PricePoint | None:
        """The newest close in the last week, or ``None`` when there is none."""
        start = (
            date.fromisoformat(ctx.today) - timedelta(days=LATEST_LOOKBACK_DAYS - 1)
        ).isoformat()
        points = await self._rows(asset, start, ctx.today, ctx)
        return points[-1] if points else None
