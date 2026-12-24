"""A fund created through the UI must be tagged and then actually appear.

This is the write-path twin of tests/ui/test_classes.py's read-side checks:
a page config can claim the right kinds and a form can pass the right
asset_extra, and an asset could still vanish if the two facts never meet in
practice. So this runs the real core.read_api / api_core.CoreApi against a
throwaway on-disk database (no fakes) and checks the round trip through
yap.ui.state, exactly as a page renders it.
"""

from __future__ import annotations

from datetime import date

from yap.ui import state
from yap.ui.api_core import CoreApi
from yap.ui.classes import config_by_slug

# Re-use the core suite's schema/db fixture; a UI-level round trip needs the
# same throwaway, schema-created database it sets up.
from tests.core.conftest import core_db  # noqa: F401


def test_a_hand_added_fund_is_tagged_qualified_and_visible_on_its_page(
    core_db: object,  # noqa: F811
) -> None:
    api = CoreApi()
    funds_cfg = config_by_slug("funds")
    mutual_cfg = config_by_slug("mutual_funds")

    api.add_value_snapshot(
        asset_class="fund",
        identifier="NEW-QUALIFIED-FUND",
        date=date(2026, 9, 10),
        value=10_000.0,
        currency="CZK",
        name="Hand-added fund",
        extra={"kind": funds_cfg.default_kind},
    )

    assets = state.assets(api, asset_class="fund")
    row = assets[assets["identifier"] == "NEW-QUALIFIED-FUND"].iloc[0]
    assert row["attrs"]["kind"] == "qualified"

    # The round trip that matters: the Funds page's own filter finds it...
    funds_ids = state.asset_ids(api, asset_class="fund", kind=funds_cfg.kind)
    assert row["id"] in funds_ids
    # ...and the Mutual Funds page's filter does not.
    mutual_ids = state.asset_ids(api, asset_class="fund", kind=mutual_cfg.kind)
    assert row["id"] not in mutual_ids


def test_a_hand_added_mutual_fund_is_tagged_mutual_and_visible_on_its_page(
    core_db: object,  # noqa: F811
) -> None:
    api = CoreApi()
    funds_cfg = config_by_slug("funds")
    mutual_cfg = config_by_slug("mutual_funds")

    api.add_trade(
        asset_class="fund",
        identifier="XX0000000033",
        date=date(2026, 9, 10),
        tx_type="BUY",
        amount=400.0,
        currency="EUR",
        quantity=5.0,
        price=80.0,
        name="A new mutual fund",
        asset_extra={"kind": mutual_cfg.default_kind},
    )

    assets = state.assets(api, asset_class="fund")
    row = assets[assets["identifier"] == "XX0000000033"].iloc[0]
    assert row["attrs"]["kind"] == "mutual"

    mutual_ids = state.asset_ids(api, asset_class="fund", kind=mutual_cfg.kind)
    assert row["id"] in mutual_ids
    funds_ids = state.asset_ids(api, asset_class="fund", kind=funds_cfg.kind)
    assert row["id"] not in funds_ids


def test_a_page_claiming_no_kinds_creates_an_untagged_asset(
    core_db: object,  # noqa: F811
) -> None:
    """Crypto's config has kind=None: a hand-added asset there stays
    untagged, exactly as before this fix -- there is nothing to inherit."""
    api = CoreApi()
    crypto_cfg = config_by_slug("crypto")
    assert crypto_cfg.kind is None
    assert crypto_cfg.default_kind is None

    api.add_trade(
        asset_class="crypto",
        identifier="SOL",
        date=date(2026, 9, 10),
        tx_type="BUY",
        amount=100.0,
        currency="USD",
        quantity=2.0,
        price=50.0,
        name="Solana",
        asset_extra=None,
    )

    assets = state.assets(api, asset_class="crypto")
    row = assets[assets["identifier"] == "SOL"].iloc[0]
    assert dict(row["attrs"]) == {}
