"""A stand-in sync connector: it needs a login and imports nothing."""

from typing import Any

from yap.core.config import ConfigError, login_config
from yap.core.models import AssetClass, LedgerRecord


class Importer:
    name = "bond_shop"
    asset_class = AssetClass.FUND
    cursor_classes = (AssetClass.FUND,)
    sources = ("bond_shop",)

    async def fetch(self, ctx: Any, since: str | None) -> list[LedgerRecord]:
        if ctx.fetch is not None:
            await ctx.fetch("GET", "https://example.invalid/")
        return []


def build(ctx: Any) -> Importer:
    login = login_config(ctx.config.section("bond_shop"))
    if not (login.user and login.password):
        raise ConfigError("config.toml has no [bond_shop] user/password")
    return Importer()
