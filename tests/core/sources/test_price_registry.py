"""Which adapter prices which asset."""

from dataclasses import replace

from yap.core.models import Asset, AssetClass, NewAsset
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.prices.registry import (
    price_sources,
    default_price_source,
    default_price_source_kind,
    source_for,
)

BASE = Asset(
    id=1,
    asset_class=AssetClass.ETF,
    identifier="IJKL",
    isin=None,
    name=None,
    currency="EUR",
    price_source=PriceSourceKind.NONE,
    source_ref=None,
    extra={},
    created_at="2026-01-01",
)


def test_registry_exposes_the_three_network_adapters() -> None:
    assert sorted(price_sources()) == ["fund_shop", "justetf", "yfinance"]
    assert all(source.name == key for key, source in price_sources().items())


def test_etf_with_an_isin_goes_to_justetf() -> None:
    asset = NewAsset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        currency="EUR",
        isin="XX0000000025",
    )

    assert default_price_source_kind(asset) is PriceSourceKind.JUSTETF
    assert default_price_source(asset) is price_sources()["justetf"]


def test_non_etf_with_an_isin_goes_to_fund_shop() -> None:
    asset = NewAsset(
        asset_class=AssetClass.FUND,
        identifier="XX0000000058",
        currency="CZK",
        isin="XX0000000058",
    )

    assert default_price_source_kind(asset) is PriceSourceKind("fund_shop")
    assert default_price_source(asset) is price_sources()["fund_shop"]


def test_a_stock_with_an_isin_goes_to_yfinance_not_fund_shop() -> None:
    """IBKR stocks arrive with an ISIN; Fund Shop is a Czech fund site."""
    asset = NewAsset(
        asset_class=AssetClass.STOCK,
        identifier="AAPL",
        currency="USD",
        isin="US0378331005",
    )

    assert default_price_source_kind(asset) is PriceSourceKind.YFINANCE
    assert default_price_source(asset) is price_sources()["yfinance"]


def test_a_bond_with_an_isin_is_still_unpriced() -> None:
    asset = NewAsset(
        asset_class=AssetClass.BOND,
        identifier="Bond XY 7.2% 2027",
        currency="CZK",
        isin="XX0000000082",
    )

    assert default_price_source_kind(asset) is PriceSourceKind.NONE
    assert default_price_source(asset) is None


def test_ticker_without_an_isin_goes_to_yfinance() -> None:
    asset = NewAsset(asset_class=AssetClass.STOCK, identifier="WRLD.DE", currency="EUR")

    assert default_price_source_kind(asset) is PriceSourceKind.YFINANCE
    assert default_price_source(asset) is price_sources()["yfinance"]


def test_crypto_with_a_source_ref_goes_to_yfinance() -> None:
    asset = NewAsset(
        asset_class=AssetClass.CRYPTO,
        identifier="BTC",
        currency="USD",
        source_ref="BTC-USD",
    )

    assert default_price_source_kind(asset) is PriceSourceKind.YFINANCE


def test_bonds_and_p2p_have_no_price_source() -> None:
    for asset_class in (AssetClass.BOND, AssetClass.P2P):
        asset = NewAsset(
            asset_class=asset_class, identifier="Bond XY 7.2% 2027", currency="CZK"
        )
        assert default_price_source_kind(asset) is PriceSourceKind.NONE
        assert default_price_source(asset) is None


def test_a_non_ticker_identifier_has_no_price_source() -> None:
    asset = NewAsset(
        asset_class=AssetClass.FUND,
        identifier="Fund House CR All-Star Selection - class A",
        currency="CZK",
    )

    assert default_price_source_kind(asset) is PriceSourceKind.NONE


def test_source_for_honours_an_explicit_price_source() -> None:
    fund_shop_etf = replace(
        BASE, isin="XX0000000025", price_source=PriceSourceKind("fund_shop")
    )

    assert (
        source_for(fund_shop_etf) is price_sources()["fund_shop"]
    ), "explicit beats the ISIN+etf rule"


def test_source_for_snapshot_and_none_assets_is_none() -> None:
    assert source_for(replace(BASE, price_source=PriceSourceKind.SNAPSHOT)) is None
    assert (
        source_for(replace(BASE, price_source=PriceSourceKind.NONE, isin=None)) is None
    )


def test_source_for_falls_back_to_the_chain_when_price_source_is_none_but_an_isin_exists() -> (
    None
):
    assert source_for(replace(BASE, isin="XX0000000025")) is price_sources()["justetf"]
