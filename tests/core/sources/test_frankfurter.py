"""Frankfurter parsing, calendar-year chunking and URL construction."""

import asyncio
import json
from asyncio import Semaphore
from dataclasses import dataclass, field

import pytest

from yap.core.sources.base import FxSource
from yap.core.sources.fx.frankfurter import (
    BASE_URL,
    SOURCE_NAME,
    FrankfurterSource,
    chunk_years,
    parse_range,
)
from yap.core.sources.http import HostLimits, HttpError
from tests.core.fakes import FakeCtx, FakeFetch, http_fixture


@dataclass
class SpyLimits(HostLimits):
    """``HostLimits`` that records every semaphore key an adapter acquires."""

    keys: list[str] = field(default_factory=list)

    def sem(self, key: str) -> Semaphore:
        self.keys.append(key)
        return super().sem(key)


def test_parse_range_flattens_dates_and_quotes_sorted() -> None:
    rates = parse_range(json.loads(http_fixture("frankfurter_range.json")), "EUR")

    assert len(rates) == 21, "7 publication days x 3 quotes"
    first = rates[0]
    assert (first.date, first.base, first.quote, first.rate) == (
        "2026-09-01",
        "EUR",
        "CZK",
        24.159,
    )
    assert first.source == "frankfurter"
    assert [r.quote for r in rates[:3]] == ["CZK", "PLN", "USD"]
    assert rates[-1].date == "2026-09-09"
    assert "2026-09-05" not in {r.date for r in rates}, "weekends are simply absent"


def test_parse_range_drops_null_and_non_positive_rates() -> None:
    payload = {
        "rates": {"2026-09-01": {"CZK": 24.1, "XXX": None, "YYY": 0.0, "ZZZ": -1.0}}
    }

    assert [r.quote for r in parse_range(payload, "EUR")] == ["CZK"]


def test_parse_range_of_an_empty_payload_is_empty() -> None:
    assert parse_range({}, "EUR") == []


def test_chunk_years_splits_on_calendar_years() -> None:
    assert chunk_years("2024-03-01", "2026-02-10") == [
        ("2024-03-01", "2024-12-31"),
        ("2025-01-01", "2025-12-31"),
        ("2026-01-01", "2026-02-10"),
    ]


def test_chunk_years_keeps_a_short_window_whole() -> None:
    assert chunk_years("2026-09-01", "2026-09-09") == [("2026-09-01", "2026-09-09")]


def test_chunk_years_of_an_inverted_window_is_empty() -> None:
    assert chunk_years("2026-09-09", "2026-09-01") == []


def test_range_builds_one_request_per_chunk_with_sorted_symbols() -> None:
    body = http_fixture("frankfurter_range.json")
    fetch = FakeFetch([body, body])
    source = FrankfurterSource()
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        source.range("EUR", ["USD", "CZK"], "2025-11-01", "2026-09-09", ctx)
    )

    assert [call[1] for call in fetch.calls] == [
        f"{BASE_URL}/2025-11-01..2025-12-31",
        f"{BASE_URL}/2026-01-01..2026-09-09",
    ]
    assert fetch.calls[0][2]["params"] == {"base": "EUR", "symbols": "CZK,USD"}
    assert len(rates) == 42, "the fixture is served for both chunks"


def test_range_of_nothing_but_the_base_makes_no_request() -> None:
    fetch = FakeFetch([])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        FrankfurterSource().range("EUR", ["eur"], "2026-09-01", "2026-09-09", ctx)
    )

    assert (rates, fetch.calls) == ([], [])


def test_range_upper_cases_the_base() -> None:
    fetch = FakeFetch([http_fixture("frankfurter_range.json")])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        FrankfurterSource().range("eur", ["czk"], "2026-09-01", "2026-09-09", ctx)
    )

    assert fetch.calls[0][2]["params"] == {"base": "EUR", "symbols": "CZK"}
    assert {r.base for r in rates} == {"EUR"}


def test_range_prefers_an_injected_fetch_and_throttles_on_the_source_name() -> None:
    injected = FakeFetch([http_fixture("frankfurter_range.json")])
    unused = FakeFetch([])
    limits = SpyLimits()
    ctx = FakeCtx(unused, limits=limits)

    rates = asyncio.run(
        FrankfurterSource(fetch=injected).range(
            "EUR", ["CZK"], "2026-09-01", "2026-09-09", ctx
        )
    )

    assert len(injected.calls) == 1 and unused.calls == []
    assert limits.keys == [SOURCE_NAME]
    assert len(rates) == 21


def test_source_is_a_frozen_hashable_fx_source() -> None:
    @dataclass
    class Jobs:
        primary: FxSource = FrankfurterSource()

    source = FrankfurterSource()

    assert isinstance(source, FxSource)
    assert source.name == SOURCE_NAME
    assert hash(source) == hash(FrankfurterSource())
    assert Jobs().primary == source

    with pytest.raises(AttributeError):
        source.name = "other"


def test_range_surfaces_an_http_error() -> None:
    fetch = FakeFetch([HttpError(f"{BASE_URL}/2026-09-01..2026-09-09", 503, "nope")])
    ctx = FakeCtx(fetch)

    with pytest.raises(HttpError):
        asyncio.run(
            FrankfurterSource().range("EUR", ["CZK"], "2026-09-01", "2026-09-09", ctx)
        )
