"""A stand-in sync connector: it needs a login and imports nothing."""

from typing import Any

from yap.core.config import ConfigError, login_config
from yap.core.models import AssetClass, LedgerRecord


class Importer:
    name = "fund_house"
    asset_class = AssetClass.FUND
    cursor_classes = (AssetClass.FUND,)
    sources = ("fund_house",)

    async def fetch(self, ctx: Any, since: str | None) -> list[LedgerRecord]:
        if ctx.fetch is not None:
            await ctx.fetch("GET", "https://example.invalid/")
        return []


def build(ctx: Any) -> Importer:
    login = login_config(ctx.config.section("fund_house"))
    if not (login.user and login.password):
        raise ConfigError("config.toml has no [fund_house] user/password")
    return Importer()
