"""yfinance runs on a worker thread; currency is cross-checked against the asset."""

import asyncio
import importlib
import logging
from asyncio import Semaphore
from dataclasses import dataclass, field, replace

import pytest

from yap.core.models import Asset, AssetClass
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.base import PriceSource
from yap.core.sources.http import HostLimits
from yap.core.sources.prices.yfinance_source import (
    SOURCE_NAME,
    YFinanceSource,
    normalize_currency,
    yfinance_symbol,
)
from tests.core.fakes import FakeCtx

STOCK = Asset(
    id=3,
    asset_class=AssetClass.STOCK,
    identifier="WRLD.DE",
    isin=None,
    name="iShares Core S&P 500",
    currency="EUR",
    price_source=PriceSourceKind.YFINANCE,
    source_ref=None,
    extra={},
    created_at="2026-01-01",
)


class StubHistory:
    """A ``HistoryFn`` that records the ``(symbol, start, end_exclusive)`` it got.

    A class rather than a closure with an attribute bolted on, so the recorded
    calls survive type checking.
    """

    def __init__(self, rows: list[tuple[str, float]], currency: str) -> None:
        self.rows = rows
        self.currency = currency
        self.calls: list[tuple[str, str, str]] = []

    def __call__(
        self, symbol: str, start: str, end_exclusive: str
    ) -> tuple[list[tuple[str, float]], str]:
        self.calls.append((symbol, start, end_exclusive))
        return self.rows, self.currency


@dataclass
class SpyLimits(HostLimits):
    """``HostLimits`` that records every semaphore key an adapter acquires."""

    keys: list[str] = field(default_factory=list)

    def sem(self, key: str) -> Semaphore:
        self.keys.append(key)
        return super().sem(key)


def test_normalize_currency_converts_pence_to_pounds() -> None:
    assert normalize_currency("GBp") == ("GBP", 100.0)
    assert normalize_currency("eur") == ("EUR", 1.0)
    assert normalize_currency("USD") == ("USD", 1.0)


def test_normalize_currency_does_not_police_a_blank_code() -> None:
    """It is a pure mapping; rejecting a missing currency is the adapter's job.

    Keeping the check at the boundary means it fires once, where the symbol is
    in hand for the error message, instead of at every call site.
    """
    assert normalize_currency("") == ("", 1.0)


def test_yfinance_symbol_prefers_source_ref() -> None:
    assert yfinance_symbol(STOCK) == "WRLD.DE"
    crypto = replace(STOCK, identifier="BTC", source_ref="BTC-USD")
    assert yfinance_symbol(crypto) == "BTC-USD"


def test_history_passes_an_exclusive_end_and_maps_rows() -> None:
    history_fn = StubHistory([("2026-09-01", 711.72), ("2026-09-02", 713.80)], "EUR")
    ctx = FakeCtx()

    points = asyncio.run(
        YFinanceSource(history_fn=history_fn).history(
            STOCK, "2026-09-01", "2026-09-09", ctx
        )
    )

    assert history_fn.calls == [("WRLD.DE", "2026-09-01", "2026-09-10")]
    assert [(p.date, p.close, p.currency, p.source) for p in points] == [
        ("2026-09-01", 711.72, "EUR", "yfinance"),
        ("2026-09-02", 713.80, "EUR", "yfinance"),
    ]
    assert {p.asset_id for p in points} == {3}


def test_history_runs_behind_the_yfinance_semaphore() -> None:
    history_fn = StubHistory([("2026-09-01", 1.0)], "EUR")
    limits = SpyLimits()

    asyncio.run(
        YFinanceSource(history_fn=history_fn).history(
            STOCK, "2026-09-01", "2026-09-01", FakeCtx(limits=limits)
        )
    )

    assert limits.keys == [SOURCE_NAME]


def test_history_drops_points_outside_the_requested_window() -> None:
    history_fn = StubHistory(
        [("2026-08-31", 1.0), ("2026-09-01", 2.0), ("2026-09-03", 3.0)], "EUR"
    )

    points = asyncio.run(
        YFinanceSource(history_fn=history_fn).history(
            STOCK, "2026-09-01", "2026-09-02", FakeCtx()
        )
    )

    assert [(p.date, p.close) for p in points] == [("2026-09-01", 2.0)]


def test_history_sorts_points_by_date() -> None:
    """yfinance is asked for a window, not a sorted list; ``latest`` takes the tail."""
    history_fn = StubHistory(
        [("2026-09-09", 2.0), ("2026-09-07", 1.0), ("2026-09-08", 3.0)], "EUR"
    )

    points = asyncio.run(
        YFinanceSource(history_fn=history_fn).history(
            STOCK, "2026-09-07", "2026-09-09", FakeCtx()
        )
    )

    assert [p.date for p in points] == ["2026-09-07", "2026-09-08", "2026-09-09"]


def test_latest_returns_the_newest_day_not_the_last_row() -> None:
    history_fn = StubHistory([("2026-09-09", 2.0), ("2026-09-08", 1.0)], "EUR")

    point = asyncio.run(
        YFinanceSource(history_fn=history_fn).latest(STOCK, FakeCtx(today="2026-09-10"))
    )

    assert point is not None
    assert (point.date, point.close) == ("2026-09-09", 2.0)


@pytest.mark.parametrize("blank", ["", "   "])
def test_history_raises_when_the_source_reports_no_quote_currency(blank: str) -> None:
    """An empty currency would be written straight into ``prices.currency``.

    A blank code silently disables the mismatch guard and only resurfaces much
    later as a missing FX rate, so the asset fails here instead and the job
    layer records it in ``sync_runs.details.failures``.
    """
    history_fn = StubHistory([("2026-09-01", 100.0)], blank)

    with pytest.raises(ValueError, match="no quote currency for WRLD.DE"):
        asyncio.run(
            YFinanceSource(history_fn=history_fn).history(
                STOCK, "2026-09-01", "2026-09-01", FakeCtx()
            )
        )


def test_history_of_an_empty_result_does_not_need_a_currency() -> None:
    """No rows is not a failure, so a missing currency alongside them is not either."""
    history_fn = StubHistory([], "")

    assert (
        asyncio.run(
            YFinanceSource(history_fn=history_fn).history(
                STOCK, "2026-09-01", "2026-09-01", FakeCtx()
            )
        )
        == []
    )


def test_history_divides_pence_quotes_by_one_hundred() -> None:
    history_fn = StubHistory([("2026-09-01", 7500.0)], "GBp")
    gbp_stock = replace(STOCK, identifier="VOD.L", currency="GBP")

    points = asyncio.run(
        YFinanceSource(history_fn=history_fn).history(
            gbp_stock, "2026-09-01", "2026-09-01", FakeCtx()
        )
    )

    assert [(p.close, p.currency) for p in points] == [(75.0, "GBP")]


def test_history_warns_when_the_quote_currency_disagrees_with_the_asset(
    caplog: pytest.LogCaptureFixture,
) -> None:
    history_fn = StubHistory([("2026-09-01", 100.0)], "PLN")

    with caplog.at_level(logging.WARNING):
        points = asyncio.run(
            YFinanceSource(history_fn=history_fn).history(
                STOCK, "2026-09-01", "2026-09-01", FakeCtx()
            )
        )

    assert "WRLD.DE" in caplog.text and "PLN" in caplog.text and "EUR" in caplog.text
    assert [record.name for record in caplog.records] == [
        "yap.core.sources.prices.yfinance_source"
    ]
    assert (
        points[0].currency == "PLN"
    ), "the source currency wins; the asset row is what is wrong"


def test_the_mismatch_warning_names_the_queried_symbol_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``BTC`` is what the portfolio calls it; ``BTC-USD`` is what was asked for."""
    history_fn = StubHistory([("2026-09-01", 100.0)], "USD")
    crypto = replace(STOCK, identifier="BTC", source_ref="BTC-USD", currency="EUR")

    with caplog.at_level(logging.WARNING):
        asyncio.run(
            YFinanceSource(history_fn=history_fn).history(
                crypto, "2026-09-01", "2026-09-01", FakeCtx()
            )
        )

    assert "BTC" in caplog.text and "BTC-USD" in caplog.text


def test_history_of_an_empty_result_is_empty() -> None:
    history_fn = StubHistory([], "EUR")

    assert (
        asyncio.run(
            YFinanceSource(history_fn=history_fn).history(
                STOCK, "2026-09-01", "2026-09-01", FakeCtx()
            )
        )
        == []
    )


def test_latest_asks_for_the_last_seven_days_and_returns_the_newest() -> None:
    history_fn = StubHistory([("2026-09-08", 1.0), ("2026-09-09", 2.0)], "EUR")
    ctx = FakeCtx(today="2026-09-10")

    point = asyncio.run(YFinanceSource(history_fn=history_fn).latest(STOCK, ctx))

    assert history_fn.calls == [("WRLD.DE", "2026-09-04", "2026-09-11")]
    assert point is not None
    assert (point.date, point.close) == ("2026-09-09", 2.0)


def test_latest_of_an_empty_result_is_none() -> None:
    history_fn = StubHistory([], "EUR")

    assert (
        asyncio.run(YFinanceSource(history_fn=history_fn).latest(STOCK, FakeCtx()))
        is None
    )


def test_yfinance_is_imported_lazily() -> None:
    """``import yfinance`` lives inside :func:`fetch_history_sync`.

    Importing the adapter must stay cheap, and the autouse ``no_network``
    fixture only patches ``yfinance.Ticker.history`` when yfinance is already
    in ``sys.modules`` -- a module-level import here would change what the
    suite is protected against.
    """
    module = importlib.import_module("yap.core.sources.prices.yfinance_source")

    assert not hasattr(module, "yf")
    assert not hasattr(module, "yfinance")


def test_source_is_a_frozen_hashable_price_source() -> None:
    @dataclass
    class Jobs:
        primary: PriceSource = YFinanceSource()

    source = YFinanceSource()

    assert isinstance(source, PriceSource)
    assert source.name == SOURCE_NAME
    assert hash(source) == hash(YFinanceSource())
    assert Jobs().primary == source

    with pytest.raises(AttributeError):
        source.name = "other"
