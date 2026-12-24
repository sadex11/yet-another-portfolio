"""A stand-in price source that claims fund ISINs."""

from typing import Any

from yap.core.models import Asset, PricePoint


class FundShopSource:
    name = "fund_shop"

    async def history(
        self, asset: Asset, start: str, end: str, ctx: Any
    ) -> list[PricePoint]:
        return []

    async def latest(self, asset: Asset, ctx: Any) -> PricePoint | None:
        return None


SOURCE = FundShopSource()
