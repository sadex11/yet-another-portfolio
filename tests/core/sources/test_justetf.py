"""JustETF returns absolute EUR closes with valuesType=MARKET_VALUE."""

import asyncio
import json
from asyncio import Semaphore
from dataclasses import dataclass, field, replace

import pytest

from yap.core.models import Asset, AssetClass
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.base import PriceSource
from yap.core.sources.http import HostLimits, HttpError
from yap.core.sources.prices.justetf import (
    PERF_URL_TEMPLATE,
    SOURCE_NAME,
    JustEtfSource,
    justetf_isin,
    parse_performance_chart,
    parse_quote,
)
from tests.core.fakes import FakeCtx, FakeFetch, http_fixture

ETF = Asset(
    id=7,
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


@dataclass
class SpyLimits(HostLimits):
    """``HostLimits`` that records every semaphore key an adapter acquires."""

    keys: list[str] = field(default_factory=list)

    def sem(self, key: str) -> Semaphore:
        self.keys.append(key)
        return super().sem(key)


def test_parse_performance_chart_returns_absolute_prices_sorted() -> None:
    points = parse_performance_chart(
        json.loads(http_fixture("justetf_performance_chart.json"))
    )

    assert points[0] == ("2026-08-01", 68.01)
    assert points[-1] == ("2026-08-06", 71.72)
    assert len(points) == 6
    assert points == sorted(points)


def test_parse_performance_chart_skips_incomplete_entries() -> None:
    payload = {
        "series": [
            {"date": "2026-08-01", "value": {"raw": 10.0}},
            {"date": "2026-08-02", "value": {}},
            {"date": None, "value": {"raw": 11.0}},
            {"value": {"raw": 12.0}},
        ]
    }

    assert parse_performance_chart(payload) == [("2026-08-01", 10.0)]


def test_parse_performance_chart_skips_non_numeric_values() -> None:
    payload = {
        "series": [
            {"date": "2026-08-01", "value": {"raw": "n/a"}},
            {"date": "2026-08-02", "value": {"raw": 10.5}},
        ]
    }

    assert parse_performance_chart(payload) == [("2026-08-02", 10.5)]


def test_parse_performance_chart_of_an_empty_payload_is_empty() -> None:
    assert parse_performance_chart({}) == []


def test_parse_quote_returns_date_and_price() -> None:
    assert parse_quote(json.loads(http_fixture("justetf_quote.json"))) == (
        "2026-09-10",
        72.84,
    )


def test_parse_quote_returns_none_when_incomplete() -> None:
    assert parse_quote({"latestQuoteDate": "2026-09-10"}) is None
    assert parse_quote({}) is None


def test_justetf_isin_prefers_isin_then_source_ref() -> None:
    assert justetf_isin(ETF) == "XX0000000025"

    assert justetf_isin(replace(ETF, isin=None, source_ref="XX0000000090")) == (
        "XX0000000090"
    )
    with pytest.raises(ValueError, match="needs an ISIN"):
        justetf_isin(replace(ETF, isin=None, source_ref=None))


def test_history_builds_the_market_value_request_and_price_points() -> None:
    fetch = FakeFetch([http_fixture("justetf_performance_chart.json")])
    ctx = FakeCtx(fetch)

    points = asyncio.run(JustEtfSource().history(ETF, "2026-08-01", "2026-09-09", ctx))

    method, url, kwargs = fetch.calls[0]
    assert (method, url) == (
        "GET",
        "https://www.justetf.com/api/etfs/XX0000000025/performance-chart",
    )
    assert kwargs["params"] == {
        "locale": "en",
        "currency": "EUR",
        "valuesType": "MARKET_VALUE",
        "reduceData": "false",
        "includeDividends": "false",
        "dateFrom": "2026-08-01",
        "dateTo": "2026-09-09",
    }
    assert points[0].asset_id == 7
    assert (points[0].date, points[0].close) == ("2026-08-01", 68.01)
    assert {p.currency for p in points} == {"EUR"}
    assert {p.source for p in points} == {"justetf"}


def test_history_drops_days_outside_the_requested_window() -> None:
    fetch = FakeFetch([http_fixture("justetf_performance_chart.json")])
    ctx = FakeCtx(fetch)

    points = asyncio.run(JustEtfSource().history(ETF, "2026-08-03", "2026-08-05", ctx))

    assert [p.date for p in points] == ["2026-08-03", "2026-08-04", "2026-08-05"]


def test_history_raises_when_the_payload_carries_no_series() -> None:
    fetch = FakeFetch([json.dumps({"latestQuote": {"raw": 72.84}})])
    ctx = FakeCtx(fetch)

    with pytest.raises(ValueError, match="no price series"):
        asyncio.run(JustEtfSource().history(ETF, "2026-08-01", "2026-09-09", ctx))


def test_history_prefers_an_injected_fetch_and_throttles_on_the_source_name() -> None:
    injected = FakeFetch([http_fixture("justetf_performance_chart.json")])
    unused = FakeFetch([])
    limits = SpyLimits()
    ctx = FakeCtx(unused, limits=limits)

    points = asyncio.run(
        JustEtfSource(fetch=injected).history(ETF, "2026-08-01", "2026-09-09", ctx)
    )

    assert len(injected.calls) == 1 and unused.calls == []
    assert limits.keys == [SOURCE_NAME]
    assert len(points) == 6


def test_history_surfaces_an_http_error() -> None:
    url = PERF_URL_TEMPLATE.format(isin="XX0000000025")
    fetch = FakeFetch([HttpError(url, 503, "nope")])
    ctx = FakeCtx(fetch)

    with pytest.raises(HttpError):
        asyncio.run(JustEtfSource().history(ETF, "2026-08-01", "2026-09-09", ctx))


def test_latest_uses_the_quote_endpoint() -> None:
    fetch = FakeFetch([http_fixture("justetf_quote.json")])
    ctx = FakeCtx(fetch)

    point = asyncio.run(JustEtfSource().latest(ETF, ctx))

    assert fetch.calls[0][1] == "https://www.justetf.com/api/etfs/XX0000000025/quote"
    assert fetch.calls[0][2]["params"] == {"locale": "en", "currency": "EUR"}
    assert point is not None
    assert (point.date, point.close, point.currency) == ("2026-09-10", 72.84, "EUR")


def test_latest_is_none_when_the_quote_is_incomplete() -> None:
    fetch = FakeFetch([json.dumps({"latestQuoteDate": "2026-09-10"})])
    ctx = FakeCtx(fetch)

    assert asyncio.run(JustEtfSource().latest(ETF, ctx)) is None


def test_source_is_a_frozen_hashable_price_source() -> None:
    @dataclass
    class Jobs:
        primary: PriceSource = JustEtfSource()

    source = JustEtfSource()

    assert isinstance(source, PriceSource)
    assert source.name == SOURCE_NAME
    assert hash(source) == hash(JustEtfSource())
    assert Jobs().primary == source

    with pytest.raises(AttributeError):
        source.name = "other"
