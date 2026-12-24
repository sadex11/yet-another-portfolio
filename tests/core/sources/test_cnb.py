"""CNB's CZK-based yearly table converted to EUR-base rates."""

import asyncio
from asyncio import Semaphore
from dataclasses import dataclass, field

import pytest

from yap.core.models import FxRate
from yap.core.sources.base import FxSource
from yap.core.sources.fx.cnb import (
    SOURCE_NAME,
    YEAR_URL,
    CnbSource,
    parse_cnb_year,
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


def rate_for(rates: list[FxRate], day: str, quote: str) -> float:
    return next(r.rate for r in rates if r.date == day and r.quote == quote)


def test_parse_converts_czk_quotes_to_eur_base() -> None:
    rates = parse_cnb_year(http_fixture("cnb_rok_2026.txt"))

    assert rate_for(rates, "2026-01-02", "CZK") == pytest.approx(24.17)
    assert rate_for(rates, "2026-01-02", "USD") == pytest.approx(1.172675, abs=1e-6)
    assert rate_for(rates, "2026-01-02", "PLN") == pytest.approx(4.211535, abs=1e-6)


def test_parse_honours_the_column_multiplier() -> None:
    rates = parse_cnb_year(http_fixture("cnb_rok_2026.txt"))

    # "100 HUF|6,304" means 6.304 CZK buys 100 HUF -> 0.06304 CZK per HUF.
    assert rate_for(rates, "2026-01-02", "HUF") == pytest.approx(383.40736, abs=1e-5)


def test_parse_reads_czech_dates_and_decimal_commas() -> None:
    rates = parse_cnb_year(http_fixture("cnb_rok_2026.txt"))

    assert sorted({r.date for r in rates}) == ["2026-01-02", "2026-01-05", "2026-09-09"]
    assert all(r.base == "EUR" and r.source == "cnb" for r in rates)
    keys = [(r.date, r.quote) for r in rates]
    assert keys == sorted(keys), "rows come out ordered by (date, quote)"


def test_parse_never_emits_eur_against_itself() -> None:
    assert "EUR" not in {
        r.quote for r in parse_cnb_year(http_fixture("cnb_rok_2026.txt"))
    }


def test_parse_of_an_empty_body_is_empty() -> None:
    assert parse_cnb_year("") == []


def test_parse_skips_rows_that_are_not_dates() -> None:
    text = "Datum|1 EUR|1 USD\nnonsense|1|2\n02.01.2026|24,170|20,611\n"

    assert [r.date for r in parse_cnb_year(text)] == ["2026-01-02", "2026-01-02"]


def test_parse_skips_rows_with_the_wrong_column_count() -> None:
    text = "Datum|1 EUR|1 USD\n02.01.2026|24,170\n05.01.2026|24,195|20,742\n"

    assert [r.date for r in parse_cnb_year(text)] == ["2026-01-05", "2026-01-05"]


def test_parse_skips_a_row_whose_eur_cell_is_unusable() -> None:
    text = "Datum|1 EUR|1 USD\n02.01.2026|-|20,611\n05.01.2026|24,195|20,742\n"

    assert {r.date for r in parse_cnb_year(text)} == {"2026-01-05"}


def test_parse_drops_a_single_unusable_cell_but_keeps_the_row() -> None:
    text = "Datum|1 EUR|1 USD|1 GBP\n02.01.2026|24,170|-|27,718\n"

    assert sorted(r.quote for r in parse_cnb_year(text)) == ["CZK", "GBP"]


def test_parse_rejects_a_header_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="column header"):
        parse_cnb_year("Datum|EUR\n02.01.2026|24,170\n")


def test_parse_rejects_a_non_numeric_multiplier() -> None:
    with pytest.raises(ValueError, match="multiplier"):
        parse_cnb_year("Datum|sto HUF\n02.01.2026|6,304\n")


def test_parse_rejects_a_body_that_is_not_the_table() -> None:
    # An error page has no pipes at all, so it would otherwise parse to [].
    with pytest.raises(ValueError, match="not the rok.txt table"):
        parse_cnb_year("<html>Service unavailable</html>")


def test_parse_rejects_a_header_with_no_currency_columns() -> None:
    with pytest.raises(ValueError, match="not the rok.txt table"):
        parse_cnb_year("Datum\n02.01.2026\n")


def test_parse_of_a_whitespace_only_body_is_still_empty() -> None:
    assert parse_cnb_year("   \n\n\t\n") == []


def test_parse_rejects_a_repeated_column_code() -> None:
    with pytest.raises(ValueError, match="USD"):
        parse_cnb_year("Datum|1 EUR|1 USD|1 USD\n02.01.2026|24,170|20,611|20,742\n")


def test_parse_rejects_a_czk_column_that_would_shadow_the_anchor() -> None:
    with pytest.raises(ValueError, match="CZK"):
        parse_cnb_year("Datum|1 EUR|1 CZK\n02.01.2026|24,170|1,5\n")


def test_parse_sorts_rows_regardless_of_feed_order() -> None:
    text = (
        "Datum|1 EUR|1 USD|1 GBP\n"
        "05.01.2026|24,195|20,742|27,880\n"
        "02.01.2026|24,170|20,611|27,718\n"
    )

    assert [(r.date, r.quote) for r in parse_cnb_year(text)] == [
        ("2026-01-02", "CZK"),
        ("2026-01-02", "GBP"),
        ("2026-01-02", "USD"),
        ("2026-01-05", "CZK"),
        ("2026-01-05", "GBP"),
        ("2026-01-05", "USD"),
    ]


def test_range_requests_one_year_at_a_time_and_filters() -> None:
    fetch = FakeFetch([http_fixture("cnb_rok_2026.txt")])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        CnbSource().range("EUR", ["USD"], "2026-01-01", "2026-01-31", ctx)
    )

    assert fetch.calls == [("GET", YEAR_URL, {"params": {"rok": "2026"}})]
    assert [(r.date, r.quote) for r in rates] == [
        ("2026-01-02", "USD"),
        ("2026-01-05", "USD"),
    ]


def test_range_spans_calendar_years_sequentially() -> None:
    fetch = FakeFetch(["", http_fixture("cnb_rok_2026.txt")])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        CnbSource().range("EUR", ["CZK"], "2025-12-01", "2026-01-31", ctx)
    )

    assert [call[2]["params"]["rok"] for call in fetch.calls] == ["2025", "2026"]
    assert [r.date for r in rates] == ["2026-01-02", "2026-01-05"]


def test_range_serves_czk_from_the_eur_column() -> None:
    fetch = FakeFetch([http_fixture("cnb_rok_2026.txt")])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        CnbSource().range("EUR", ["czk"], "2026-09-09", "2026-09-09", ctx)
    )

    assert [(r.quote, r.rate) for r in rates] == [("CZK", 24.250)]


def test_range_omits_a_quote_the_table_does_not_carry() -> None:
    fetch = FakeFetch([http_fixture("cnb_rok_2026.txt")])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        CnbSource().range("EUR", ["USD", "XXX"], "2026-01-01", "2026-01-02", ctx)
    )

    assert [r.quote for r in rates] == ["USD"]


def test_range_of_nothing_but_the_base_makes_no_request() -> None:
    fetch = FakeFetch([])
    ctx = FakeCtx(fetch)

    rates = asyncio.run(
        CnbSource().range("EUR", ["eur"], "2026-01-01", "2026-01-31", ctx)
    )

    assert (rates, fetch.calls) == ([], [])


def test_range_refuses_a_non_eur_base() -> None:
    with pytest.raises(ValueError, match="EUR-base"):
        asyncio.run(
            CnbSource().range("USD", ["CZK"], "2026-01-01", "2026-01-31", FakeCtx())
        )


def test_range_prefers_an_injected_fetch_and_throttles_on_the_source_name() -> None:
    injected = FakeFetch([http_fixture("cnb_rok_2026.txt")])
    unused = FakeFetch([])
    limits = SpyLimits()
    ctx = FakeCtx(unused, limits=limits)

    rates = asyncio.run(
        CnbSource(fetch=injected).range("eur", ["USD"], "2026-01-01", "2026-01-31", ctx)
    )

    assert len(injected.calls) == 1 and unused.calls == []
    assert limits.keys == [SOURCE_NAME]
    assert [r.base for r in rates] == ["EUR", "EUR"]


def test_range_surfaces_an_http_error() -> None:
    fetch = FakeFetch([HttpError(YEAR_URL, 503, "nope")])
    ctx = FakeCtx(fetch)

    with pytest.raises(HttpError):
        asyncio.run(CnbSource().range("EUR", ["USD"], "2026-01-01", "2026-01-31", ctx))


def test_source_is_a_frozen_hashable_fx_source() -> None:
    @dataclass
    class Jobs:
        primary: FxSource = CnbSource()

    source = CnbSource()

    assert isinstance(source, FxSource)
    assert source.name == SOURCE_NAME
    assert hash(source) == hash(CnbSource())
    assert Jobs().primary == source

    with pytest.raises(AttributeError):
        source.name = "other"
