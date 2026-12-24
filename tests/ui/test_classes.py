from __future__ import annotations

import pytest

from yap.core.asset_kinds import (
    FUND_KIND_MUTUAL,
    FUND_KIND_QUALIFIED,
    KINDS_BY_ASSET_CLASS,
)
from yap.ui.classes import CONFIGS, AssetClassConfig, config_by_slug


def test_seven_configs_in_dashboard_order() -> None:
    assert [cfg.key for cfg in CONFIGS] == [
        "etf",
        "stock",
        "crypto",
        "bond",
        "fund",
        "mutual_fund",
        "p2p",
    ]


def test_slugs_and_labels_are_unique() -> None:
    assert len({cfg.slug for cfg in CONFIGS}) == 7
    assert len({cfg.label for cfg in CONFIGS}) == 7


def test_fund_pages_split_one_asset_class_by_kind() -> None:
    funds = [cfg for cfg in CONFIGS if cfg.asset_class == "fund"]
    claimed: set[str] = set()
    for cfg in funds:
        assert cfg.kind is not None
        claimed.update((cfg.kind,) if isinstance(cfg.kind, str) else cfg.kind)
    assert claimed == {"qualified", "mutual", "snapshot", "pension", "fund_house"}
    assert all(cfg.kind is None for cfg in CONFIGS if cfg.asset_class != "fund")


def test_every_known_kind_is_claimed_by_a_page() -> None:
    """Every ``extra.kind`` an importer/migration can write must be claimed.

    A page whose ``kind`` is ``None`` filters nothing, so it claims every
    kind that class can ever have. A page with a specific kind (or tuple of
    kinds) claims only those. If a kind exists in
    ``asset_kinds.KINDS_BY_ASSET_CLASS`` but no page's ``kind`` covers it,
    its assets are written but never rendered on any per-class page -- the
    exact gap that stranded the "pension" and "fund_house" fund kinds. Adding a kind
    on either side (a new writer, or narrowing a page's claim) without
    updating the other fails this test.
    """
    for asset_class, kinds in KINDS_BY_ASSET_CLASS.items():
        pages = [cfg for cfg in CONFIGS if cfg.asset_class == asset_class]
        assert pages, f"no page config claims asset_class {asset_class!r}"

        claimed: set[str] = set()
        for cfg in pages:
            if cfg.kind is None:
                claimed = set(kinds)
                break
            claimed.update((cfg.kind,) if isinstance(cfg.kind, str) else cfg.kind)

        missing = set(kinds) - claimed
        assert not missing, (
            f"{asset_class!r} kinds {sorted(missing)} are written by an "
            "importer/migration but no AssetClassConfig in ui/classes.py "
            "claims them -- those assets would be invisible on every "
            "per-class page"
        )


def test_market_price_flags_match_the_schema() -> None:
    priced = {cfg.key for cfg in CONFIGS if cfg.has_market_price}
    assert priced == {"etf", "stock", "crypto", "mutual_fund"}


def test_income_labels_and_headline_modes() -> None:
    by_key = {cfg.key: cfg for cfg in CONFIGS}
    assert by_key["stock"].income_label == "Dividends"
    assert by_key["bond"].income_label == "Interest"
    assert by_key["p2p"].income_label == "Earnings"
    assert by_key["etf"].income_label is None
    assert by_key["p2p"].headline_pl == "income"
    assert by_key["stock"].headline_pl == "pl_plus_income"
    assert by_key["etf"].headline_pl == "pl"


def test_import_platforms() -> None:
    by_key = {cfg.key: cfg for cfg in CONFIGS}
    assert by_key["etf"].import_platforms == ("Broker X",)
    assert by_key["mutual_fund"].import_platforms == ("Fund Shop",)
    assert by_key["p2p"].import_platforms == ("Lender A", "Lender B")
    assert by_key["bond"].import_platforms == ()


def test_icons_are_material_names() -> None:
    from streamlit.material_icon_names import ALL_MATERIAL_ICONS

    for cfg in CONFIGS:
        assert cfg.icon.startswith(":material/") and cfg.icon.endswith(":")
        assert cfg.icon[len(":material/") : -1] in ALL_MATERIAL_ICONS


def test_config_by_slug() -> None:
    assert config_by_slug("mutual_funds").key == "mutual_fund"
    with pytest.raises(KeyError):
        config_by_slug("nope")


def test_every_page_claiming_kinds_declares_a_default_among_them() -> None:
    """A page that splits an asset class by kind must say what a new,
    hand-added asset gets tagged with -- otherwise it would be created and
    then be invisible on every page, exactly like the bug this guards."""
    for cfg in CONFIGS:
        if cfg.kind is None:
            assert cfg.default_kind is None
            continue
        kinds = (cfg.kind,) if isinstance(cfg.kind, str) else cfg.kind
        assert (
            cfg.default_kind is not None
        ), f"{cfg.key!r} claims kinds {kinds} but has no default_kind"
        assert cfg.default_kind in kinds


def test_funds_default_to_qualified_not_migration_provenance() -> None:
    by_key = {cfg.key: cfg for cfg in CONFIGS}
    assert by_key["fund"].default_kind == FUND_KIND_QUALIFIED
    assert by_key["mutual_fund"].default_kind == FUND_KIND_MUTUAL


def _bogus_config(
    *, kind: str | tuple[str, ...] | None, default_kind: str | None
) -> AssetClassConfig:
    return AssetClassConfig(
        key="bogus",
        slug="bogus",
        label="Bogus",
        icon=":material/savings:",
        asset_class="fund",
        kind=kind,
        has_market_price=False,
        identifier_label="Fund",
        value_label="Fund value",
        income_label=None,
        headline_pl="pl",
        empty_hint="",
        default_kind=default_kind,
    )


def test_a_page_config_cannot_claim_kinds_without_a_default() -> None:
    """AssetClassConfig fails fast (not silently at runtime) when a new page
    claims kinds but does not say which one a new asset should get."""
    with pytest.raises(ValueError):
        _bogus_config(kind=("qualified", "pension"), default_kind=None)
    with pytest.raises(ValueError):
        _bogus_config(kind=("qualified", "pension"), default_kind="mutual")
    with pytest.raises(ValueError):
        _bogus_config(kind=None, default_kind="qualified")
    # Valid: does not raise.
    _bogus_config(kind=("qualified", "pension"), default_kind="qualified")
