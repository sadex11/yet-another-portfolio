"""Which adapter prices which asset.

The chain: an explicit ``assets.price_source`` wins; otherwise an ISIN goes to
the adapter registered for the asset's class (justETF for an ``etf``, or a
connector that claims the class in ``[prices] isin_classes``); anything left
with a ticker-shaped symbol goes to yfinance, and everything else is unpriced
(bonds and P2P are valued from their transactions; funds without a unit price
carry ``snapshot`` rows written by their importer).

The ISIN rules are deliberately class-aware rather than "any ISIN goes to one
place": a broker reports stocks *with* an ISIN, and a fund site answers 404 for
anything that is not one of its funds.

Note the name collision: ``models.PriceSource`` is the enum stored in the
database and is imported here as ``PriceSourceKind``; the bare ``PriceSource``
is the adapter Protocol from ``sources/base.py``.
"""

from __future__ import annotations

import re

from yap.core import connectors
from yap.core.models import Asset, AssetClass, NewAsset
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.base import PriceSource
from yap.core.sources.prices.justetf import JustEtfSource
from yap.core.sources.prices.yfinance_source import YFinanceSource

#: The adapters are stateless and frozen, so one instance each is enough.
_BUILTIN: tuple[PriceSource, ...] = (JustEtfSource(), YFinanceSource())


def price_sources() -> dict[str, PriceSource]:
    """Every adapter, keyed by the value stored in ``assets.price_source``."""
    found = {source.name: source for source in _BUILTIN}
    for item in connectors.load().values():
        if item.prices:
            source = connectors.module(item, "prices").SOURCE
            found[source.name] = source
    return found


def isin_sources() -> dict[AssetClass, PriceSourceKind]:
    """Where an ISIN of each class is looked up. A connector's claim wins."""
    found = {AssetClass.ETF: PriceSourceKind.JUSTETF}
    for item in connectors.load().values():
        if item.prices and item.isin_classes:
            name = connectors.module(item, "prices").SOURCE.name
            for asset_class in item.isin_classes:
                found[AssetClass(asset_class)] = PriceSourceKind(name)
    return found


#: A yfinance symbol: ``BTC-USD``, ``WRLD.DE``, ``PEN.WA``, ``AAPL``. An ISIN
#: is twelve characters and so never matches.
_TICKER_RE = re.compile(r"^[A-Z0-9]{1,8}([.\-][A-Z0-9]{1,6})?$")

#: Classes valued from their own transactions, never from a price feed.
_UNPRICED_CLASSES = frozenset({AssetClass.BOND, AssetClass.P2P})


def _looks_like_a_ticker(identifier: str) -> bool:
    return bool(_TICKER_RE.match(identifier.strip()))


def default_price_source_kind(asset: NewAsset | Asset) -> PriceSourceKind:
    """The ``assets.price_source`` value a freshly discovered asset should get."""
    if asset.asset_class in _UNPRICED_CLASSES:
        return PriceSourceKind.NONE
    if asset.isin:
        by_isin = isin_sources().get(asset.asset_class)
        if by_isin is not None:
            return by_isin
    symbol = asset.source_ref or asset.identifier
    if symbol and _looks_like_a_ticker(symbol):
        return PriceSourceKind.YFINANCE
    return PriceSourceKind.NONE


def default_price_source(asset: NewAsset | Asset) -> PriceSource | None:
    """The adapter for :func:`default_price_source_kind`, or ``None`` if unpriced."""
    return price_sources().get(default_price_source_kind(asset).value)


def source_for(asset: Asset) -> PriceSource | None:
    """The adapter for a stored asset: explicit ``price_source`` first, then the chain.

    A stored ``none`` is a decision, not a gap, so it stays unpriced -- the one
    thing that reopens it is an ISIN that arrived after the row was written
    (importers without an ISIN column write ``none`` for bare symbols). An
    unknown enum member raises :exc:`KeyError` rather than silently pricing
    nothing.
    """
    kind = asset.price_source
    if kind is PriceSourceKind.SNAPSHOT:
        return None
    if kind is PriceSourceKind.NONE:
        return default_price_source(asset) if asset.isin else None
    return price_sources()[kind.value]
