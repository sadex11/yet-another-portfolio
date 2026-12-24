"""Which currencies, which window, and what happens when Frankfurter is down."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest

from yap.core.models import AssetClass, FxRate, TxType
from yap.core.repositories import fx as fx_repo
from yap.core.sources.base import FxSource, SourceCtx
from yap.core.sources.fx.cnb import CnbSource
from yap.core.sources.fx.frankfurter import FrankfurterSource
from yap.core.sync.context import SyncContext
from yap.core.sync.jobs_fx import BASE, FxJob, scan_currencies
from yap.core.sync.orchestrator import Job
from tests.core.conftest import Seeder


class StubFxSource:
    def __init__(
        self,
        name: str,
        rates: list[FxRate] | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.name = name
        self._rates = rates or []
        self._raises = raises
        self.calls: list[tuple[str, tuple[str, ...], str, str]] = []

    async def range(
        self, base: str, quotes: Sequence[str], start: str, end: str, ctx: SourceCtx
    ) -> list[FxRate]:
        self.calls.append((base, tuple(sorted(quotes)), start, end))
        if self._raises is not None:
            raise self._raises
        return list(self._rates)


#: The sample config already carries these; spelled out so the tests are explicit.
FLOOR = {
    "display_currencies": ("CZK", "EUR", "USD"),
    "price_history_floor": "2015-01-01",
}

#: A message shaped like the ones an HTTP client raises: the secret lives in the
#: query string, which is exactly what must never reach ``details`` or the log.
LEAKY_MESSAGE = (
    "GET https://fx.example/v1/2026-09-01..2026-09-10?token=SUPERSECRET failed"
)


def test_scan_currencies_unions_assets_transactions_and_prices(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.asset(asset_class=AssetClass.STOCK, identifier="PEN.WA", currency="PLN")
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2024-03-05", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    seed.price(asset_id=etf, date="2024-03-06", close=60.0, currency="EUR")

    scan = scan_currencies(conn)

    # EUR is the base of ``fx_rates`` and never a quote, so the scan drops it.
    assert scan.quotes == frozenset({"PLN", "CZK"})
    assert scan.first_date == "2024-03-05"


def test_scan_never_returns_the_base_currency(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2024-03-05", type=TxType.BUY, amount=100.0, currency="EUR"
    )
    seed.price(asset_id=etf, date="2024-03-06", close=60.0, currency="EUR")

    scan = scan_currencies(conn)

    assert BASE not in scan.quotes
    assert scan.quotes == frozenset()
    # The base is dropped from the quotes only: an all-EUR ledger still dates
    # its own history, or a display currency would get no rates at all.
    assert scan.first_date == "2024-03-05"


def test_scan_of_an_empty_database_has_no_dates(conn: sqlite3.Connection) -> None:
    scan = scan_currencies(conn)

    assert scan.quotes == frozenset()
    assert scan.first_date is None


def test_job_requests_display_currencies_plus_data_currencies_minus_eur(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    stock = seed.asset(
        asset_class=AssetClass.STOCK, identifier="PEN.WA", currency="PLN"
    )
    seed.tx(
        asset_id=stock, date="2024-03-05", type=TxType.BUY, amount=100.0, currency="PLN"
    )
    source = StubFxSource(
        "frankfurter",
        [FxRate(date="2024-03-05", quote="CZK", rate=25.0, source="frankfurter")],
    )
    job = FxJob(primary=source, fallback=None)

    result = asyncio.run(job.run(make_ctx(sync_overrides=FLOOR)))

    assert source.calls == [("EUR", ("CZK", "PLN", "USD"), "2024-03-05", "2026-09-10")]
    assert result.status == "success"
    assert result.rows_written == 1
    assert result.details["source"] == "frankfurter"


def test_job_starts_at_the_history_floor_when_transactions_predate_it(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2009-01-05", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    source = StubFxSource("frankfurter")

    asyncio.run(
        FxJob(primary=source, fallback=None).run(make_ctx(sync_overrides=FLOOR))
    )

    assert source.calls[0][2] == "2015-01-01"


def test_an_explicit_since_wins_over_the_history_floor(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """The floor bounds the default start, never a date the operator typed."""
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2020-06-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    source = StubFxSource("frankfurter")

    asyncio.run(
        FxJob(primary=source, fallback=None).run(
            make_ctx(sync_overrides=FLOOR, since="2009-01-01")
        )
    )

    assert source.calls[0][2] == "2009-01-01"


def test_an_all_eur_ledger_still_dates_the_window_it_needs(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """A EUR-only ledger must not fetch the display currencies from the floor."""
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2020-06-01", type=TxType.BUY, amount=100.0, currency="EUR"
    )
    source = StubFxSource("frankfurter")

    result = asyncio.run(
        FxJob(primary=source, fallback=None).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert source.calls[0][1] == ("CZK", "USD")
    assert source.calls[0][2] == "2020-06-01"


def test_the_window_ends_on_the_last_business_day_not_on_today(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """A Saturday run asks for Friday: a day the markets were shut is not fetched."""
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    source = StubFxSource("frankfurter")
    saturday = replace(make_ctx(sync_overrides=FLOOR), today="2026-09-12")

    result = asyncio.run(FxJob(primary=source, fallback=None).run(saturday))

    assert source.calls[0][3] == "2026-09-11"
    assert result.details["end"] == "2026-09-11"


def test_a_source_that_returns_nothing_says_so_in_the_details(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """An API that quietly stops serving data must not look like a served window."""
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    source = StubFxSource(
        "frankfurter",
        [FxRate(date="2026-09-01", quote="CZK", rate=24.2, source="frankfurter")],
    )

    result = asyncio.run(
        FxJob(primary=source, fallback=None).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.details["rates"] == 1
    assert result.details["no_rates"] == ["USD"], "CZK was served, USD was not"


def test_job_is_skipped_when_every_quote_is_already_covered(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    fx_repo.upsert_many(
        conn,
        [
            FxRate(date=day, quote=quote, rate=1.0, source="frankfurter")
            for quote in ("CZK", "USD")
            for day in ("2026-09-01", "2026-09-10")
        ],
    )
    source = StubFxSource("frankfurter")

    result = asyncio.run(
        FxJob(primary=source, fallback=None).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "skipped"
    assert source.calls == [], "a covered range must cost zero requests"


def test_job_is_skipped_when_nothing_needs_a_quote(
    make_ctx: Callable[..., SyncContext],
) -> None:
    source = StubFxSource("frankfurter")
    ctx = make_ctx(
        sync_overrides={"display_currencies": (), "price_history_floor": "2015-01-01"}
    )

    result = asyncio.run(FxJob(primary=source, fallback=None).run(ctx))

    assert result.status == "skipped"
    assert result.details["reason"] == "no quotes"
    assert source.calls == []


def test_job_is_skipped_when_no_row_dates_the_history(
    make_ctx: Callable[..., SyncContext],
) -> None:
    source = StubFxSource("frankfurter")
    ctx = make_ctx(
        sync_overrides={
            "display_currencies": ("CZK", "EUR"),
            "price_history_floor": None,
        }
    )

    result = asyncio.run(FxJob(primary=source, fallback=None).run(ctx))

    assert result.status == "skipped"
    assert result.details["reason"] == "no dated rows yet"
    assert source.calls == []


def test_job_falls_back_to_cnb_for_the_whole_window(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    primary = StubFxSource("frankfurter", raises=RuntimeError("503"))
    fallback = StubFxSource(
        "cnb", [FxRate(date="2026-09-01", quote="CZK", rate=24.25, source="cnb")]
    )

    result = asyncio.run(
        FxJob(primary=primary, fallback=fallback).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.details["source"] == "cnb"
    assert str(result.details["primary_error"]).startswith("RuntimeError")
    assert fallback.calls[0][1] == ("CZK", "USD")
    assert fallback.calls[0][2:] == primary.calls[0][2:], "the same whole window"
    assert conn.execute("SELECT COUNT(*) FROM fx_rates").fetchone()[0] == 1


def test_a_primary_that_fails_mid_window_leaves_none_of_its_rows(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    """The job writes once, after a whole window: a half-served primary stores nothing.

    ``PartialFxSource`` is Frankfurter failing on its second calendar chunk with
    the first one already parsed -- the rows exist inside the adapter and must
    still never reach ``fx_rates``, or the run would mix two publication
    cut-offs in one table.
    """

    class PartialFxSource(StubFxSource):
        async def range(
            self, base: str, quotes: Sequence[str], start: str, end: str, ctx: SourceCtx
        ) -> list[FxRate]:
            self.calls.append((base, tuple(sorted(quotes)), start, end))
            self.parsed = [
                FxRate(date="2025-01-02", quote="CZK", rate=25.1, source="frankfurter")
            ]
            raise RuntimeError("chunk 2 of 2: 503")

    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2025-01-02", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    primary = PartialFxSource("frankfurter")
    fallback = StubFxSource(
        "cnb", [FxRate(date="2025-01-02", quote="CZK", rate=24.25, source="cnb")]
    )

    result = asyncio.run(
        FxJob(primary=primary, fallback=fallback).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.rows_written == 1
    assert [row[0] for row in conn.execute("SELECT DISTINCT source FROM fx_rates")] == [
        "cnb"
    ]


def test_the_recorded_primary_error_carries_no_query_string(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    primary = StubFxSource("frankfurter", raises=RuntimeError(LEAKY_MESSAGE))
    fallback = StubFxSource(
        "cnb", [FxRate(date="2026-09-01", quote="CZK", rate=24.25, source="cnb")]
    )

    result = asyncio.run(
        FxJob(primary=primary, fallback=fallback).run(make_ctx(sync_overrides=FLOOR))
    )

    recorded = str(result.details["primary_error"])
    assert "SUPERSECRET" not in recorded
    assert "?" not in recorded.replace("?<redacted>", "")


def test_job_fails_when_both_sources_fail(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    primary = StubFxSource("frankfurter", raises=RuntimeError("503"))
    fallback = StubFxSource("cnb", raises=RuntimeError("also down"))

    with pytest.raises(RuntimeError, match="also down"):
        asyncio.run(
            FxJob(primary=primary, fallback=fallback).run(
                make_ctx(sync_overrides=FLOOR)
            )
        )


def test_job_fails_when_the_primary_fails_and_there_is_no_fallback(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    primary = StubFxSource("frankfurter", raises=RuntimeError("503"))

    with pytest.raises(RuntimeError, match="503"):
        asyncio.run(
            FxJob(primary=primary, fallback=None).run(make_ctx(sync_overrides=FLOOR))
        )


def test_dry_run_fetches_but_writes_nothing(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=1.0, currency="CZK"
    )
    source = StubFxSource(
        "frankfurter",
        [FxRate(date="2026-09-01", quote="CZK", rate=24.2, source="frankfurter")],
    )
    ctx = make_ctx(sync_overrides=FLOOR, dry_run=True)

    result = asyncio.run(FxJob(primary=source, fallback=None).run(ctx))

    assert source.calls, "dry-run still exercises the network path"
    assert result.rows_written == 0
    assert conn.execute("SELECT COUNT(*) FROM fx_rates").fetchone()[0] == 0


def test_fx_job_is_a_job_with_the_real_sources_as_defaults() -> None:
    """The annotations are the assertion: mypy checks every ``Job`` member."""
    job: Job = FxJob()
    primary: FxSource = FxJob().primary

    assert isinstance(job, Job)
    assert job.name == "fx"
    assert primary == FrankfurterSource()
    assert FxJob() == FxJob(primary=FrankfurterSource(), fallback=CnbSource())
