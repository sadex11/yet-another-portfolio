"""The Protocols must accept minimal structural implementations."""

import asyncio
from typing import Any

from yap.core.models import (
    Asset,
    AssetClass,
    FxRate,
    LedgerRecord,
    PricePoint,
)
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.base import (
    BrokerImporter,
    FxSource,
    PriceSource,
    SnapshotImporter,
    SourceCtx,
)
from tests.core.fakes import FakeCtx


class StubPriceSource:
    name = "stub"

    async def history(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        return [
            PricePoint(
                asset_id=asset.id,
                date=start,
                close=1.0,
                currency="EUR",
                source=self.name,
            )
        ]

    async def latest(self, asset: Asset, ctx: SourceCtx) -> PricePoint | None:
        return None


class StubFxSource:
    name = "stub-fx"

    async def range(
        self, base: str, quotes: Any, start: str, end: str, ctx: SourceCtx
    ) -> list[FxRate]:
        return [
            FxRate(date=start, base=base, quote=q, rate=1.0, source=self.name)
            for q in quotes
        ]


class StubBroker:
    name = "stub-broker"
    asset_class = AssetClass.STOCK
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.STOCK,)
    sources: tuple[str, ...] = ("stub-broker",)

    async def fetch(self, ctx: SourceCtx, since: str | None) -> list[LedgerRecord]:
        return []

    async def snapshots(self, ctx: SourceCtx) -> list[PricePoint]:
        return []


ASSET = Asset(
    id=1,
    asset_class=AssetClass.ETF,
    identifier="IJKL",
    isin="XX0000000025",
    name="iShares Physical Gold ETC",
    currency="EUR",
    price_source=PriceSourceKind.JUSTETF,
    source_ref=None,
    extra={},
    created_at="2026-01-01",
)


def test_stubs_satisfy_the_protocols() -> None:
    price: PriceSource = StubPriceSource()
    fx: FxSource = StubFxSource()
    broker: BrokerImporter = StubBroker()
    snap: SnapshotImporter = StubBroker()
    ctx: SourceCtx = FakeCtx()

    assert (
        asyncio.run(price.history(ASSET, "2026-09-01", "2026-09-10", ctx))[0].close
        == 1.0
    )
    assert asyncio.run(price.latest(ASSET, ctx)) is None
    assert (
        asyncio.run(fx.range("EUR", ["CZK"], "2026-09-01", "2026-09-10", ctx))[0].quote
        == "CZK"
    )
    assert asyncio.run(broker.fetch(ctx, None)) == []
    assert asyncio.run(snap.snapshots(ctx)) == []


def test_fake_ctx_is_recognised_as_a_source_ctx() -> None:
    assert isinstance(FakeCtx(), SourceCtx)
