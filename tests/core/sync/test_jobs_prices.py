"""Per-asset windows, per-asset failures, --assets filtering, latest top-up."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable

from yap.core.models import Asset, AssetClass, PricePoint, TxType
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.sources.base import PriceSource, SourceCtx
from yap.core.sources.prices.registry import source_for
from yap.core.sync.context import SyncContext
from yap.core.sync.jobs_prices import PricesJob, first_transaction_date
from yap.core.sync.orchestrator import Job
from tests.core.conftest import Seeder


class StubSource:
    def __init__(
        self,
        name: str = "stub",
        points: list[tuple[str, float]] | None = None,
        latest_point: tuple[str, float] | None = None,
        raises: Exception | None = None,
        latest_raises: Exception | None = None,
    ) -> None:
        self.name = name
        self._points = points or []
        self._latest = latest_point
        self._raises = raises
        self._latest_raises = latest_raises
        self.history_calls: list[tuple[int, str, str]] = []
        self.latest_calls: list[int] = []

    async def history(
        self, asset: Asset, start: str, end: str, ctx: SourceCtx
    ) -> list[PricePoint]:
        self.history_calls.append((asset.id, start, end))
        if self._raises is not None:
            raise self._raises
        return [
            PricePoint(asset.id, day, close, "EUR", self.name)
            for day, close in self._points
        ]

    async def latest(self, asset: Asset, ctx: SourceCtx) -> PricePoint | None:
        self.latest_calls.append(asset.id)
        if self._latest_raises is not None:
            raise self._latest_raises
        if self._latest is None:
            return None
        day, close = self._latest
        return PricePoint(asset.id, day, close, "EUR", self.name)


#: The sample config already carries this floor; spelled out so it is explicit.
FLOOR = {"price_history_floor": "2015-01-01"}

#: A message shaped like the ones an HTTP client raises: the secret lives in the
#: query string, which is exactly what must never reach ``details`` or the log.
LEAKY_MESSAGE = "GET https://prices.example/quote?token=SUPERSECRET failed"


def test_first_transaction_date(conn: sqlite3.Connection, seed: Seeder) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2024-05-02", type=TxType.BUY, amount=10.0)
    seed.tx(asset_id=etf, date="2024-03-05", type=TxType.BUY, amount=10.0)

    assert first_transaction_date(conn, etf) == "2024-03-05"
    assert first_transaction_date(conn, 999) is None


def test_backfills_from_the_first_transaction_and_writes_points(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2024-03-05", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[("2024-03-05", 60.0), ("2026-09-10", 72.84)])

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert source.history_calls == [(etf, "2024-03-05", "2026-09-10")]
    assert result.status == "success"
    assert result.rows_written == 2
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 2


def test_skips_assets_whose_coverage_is_complete(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    seed.price(asset_id=etf, date="2026-09-01", close=70.0, currency="EUR")
    seed.price(asset_id=etf, date="2026-09-10", close=72.0, currency="EUR")
    source = StubSource()

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert source.history_calls == []
    assert result.status == "skipped"
    assert result.details["skipped"] == 1
    assert result.details["reason"]


def test_skips_assets_with_no_price_source(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    bond = seed.asset(
        asset_class=AssetClass.BOND,
        identifier="Bond XY",
        price_source=PriceSourceKind.NONE,
    )
    seed.tx(
        asset_id=bond,
        date="2024-01-01",
        type=TxType.BUY,
        amount=1000.0,
        currency="CZK",
    )

    result = asyncio.run(
        PricesJob(resolve=lambda a: None).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "skipped"
    assert result.details["unpriced"] == 1


def test_one_asset_failing_does_not_stop_the_others(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    good = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    bad = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="BROKEN",
        price_source=PriceSourceKind.JUSTETF,
    )
    for asset_id in (good, bad):
        seed.tx(asset_id=asset_id, date="2026-09-01", type=TxType.BUY, amount=10.0)
    ok = StubSource(points=[("2026-09-10", 1.0)])
    broken = StubSource(raises=RuntimeError("404"))

    result = asyncio.run(
        PricesJob(resolve=lambda a: ok if a.identifier == "IJKL" else broken).run(
            make_ctx(sync_overrides=FLOOR)
        )
    )

    assert result.status == "success"
    assert result.rows_written == 1
    assert result.details["failures"] == {"etf:BROKEN": "RuntimeError: 404"}


def test_a_source_raising_value_error_is_isolated_like_any_other_failure(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """The yfinance adapter raises ``ValueError`` for a quote with no currency."""
    good = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    bad = seed.asset(
        asset_class=AssetClass.STOCK,
        identifier="PEN.WA",
        price_source=PriceSourceKind.YFINANCE,
    )
    for asset_id in (good, bad):
        seed.tx(asset_id=asset_id, date="2026-09-01", type=TxType.BUY, amount=10.0)
    ok = StubSource(points=[("2026-09-10", 1.0)])
    broken = StubSource(raises=ValueError("no currency for PEN.WA"))

    result = asyncio.run(
        PricesJob(resolve=lambda a: ok if a.identifier == "IJKL" else broken).run(
            make_ctx(sync_overrides=FLOOR)
        )
    )

    assert result.status == "success"
    assert result.rows_written == 1
    assert result.details["failures"] == {
        "stock:PEN.WA": "ValueError: no currency for PEN.WA"
    }


def test_failure_reasons_are_redacted(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)

    result = asyncio.run(
        PricesJob(resolve=lambda a: StubSource(raises=RuntimeError(LEAKY_MESSAGE))).run(
            make_ctx(sync_overrides=FLOOR)
        )
    )

    reason = result.details["failures"]["etf:IJKL"]  # type: ignore[index]
    assert "SUPERSECRET" not in reason
    assert "?<redacted>" in reason


def test_the_job_fails_when_every_attempted_asset_fails(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)

    result = asyncio.run(
        PricesJob(resolve=lambda a: StubSource(raises=RuntimeError("404"))).run(
            make_ctx(sync_overrides=FLOOR)
        )
    )

    assert result.status == "failed"
    assert result.details["failures"] == {"etf:IJKL": "RuntimeError: 404"}


def test_two_assets_sharing_an_identifier_keep_separate_verdicts(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """``assets`` is unique on (class, identifier), so the key must carry both.

    Keyed by the identifier alone, an ETF and a fund both called ``DUP`` would
    collapse into one ``failures`` entry -- one reason lost, and a run where
    everything failed reporting ``success``.
    """
    for asset_class in (AssetClass.ETF, AssetClass.FUND):
        asset_id = seed.asset(
            asset_class=asset_class,
            identifier="DUP",
            price_source=PriceSourceKind.JUSTETF,
        )
        seed.tx(asset_id=asset_id, date="2026-09-01", type=TxType.BUY, amount=10.0)

    def resolve(asset: Asset) -> PriceSource:
        return StubSource(raises=RuntimeError(f"404 for {asset.asset_class.value}"))

    result = asyncio.run(PricesJob(resolve=resolve).run(make_ctx(sync_overrides=FLOOR)))

    assert result.status == "failed"
    assert result.details["failures"] == {
        "etf:DUP": "RuntimeError: 404 for etf",
        "fund:DUP": "RuntimeError: 404 for fund",
    }


def test_a_shared_identifier_does_not_make_a_partial_failure_look_total(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    for asset_class in (AssetClass.ETF, AssetClass.FUND):
        asset_id = seed.asset(
            asset_class=asset_class,
            identifier="DUP",
            price_source=PriceSourceKind.JUSTETF,
        )
        seed.tx(asset_id=asset_id, date="2026-09-01", type=TxType.BUY, amount=10.0)
    ok = StubSource(points=[("2026-09-10", 1.0)])
    broken = StubSource(raises=RuntimeError("404"))

    result = asyncio.run(
        PricesJob(
            resolve=lambda a: ok if a.asset_class is AssetClass.ETF else broken
        ).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.rows_written == 1
    assert result.details["failures"] == {"fund:DUP": "RuntimeError: 404"}


def test_assets_filter_restricts_the_job(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    for identifier in ("IJKL", "WRLD.DE"):
        asset_id = seed.asset(
            asset_class=AssetClass.ETF,
            identifier=identifier,
            price_source=PriceSourceKind.JUSTETF,
        )
        seed.tx(asset_id=asset_id, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[("2026-09-10", 1.0)])

    ctx = make_ctx(sync_overrides=FLOOR, asset_filter=("IJKL",))
    result = asyncio.run(PricesJob(resolve=lambda a: source).run(ctx))

    assert len(source.history_calls) == 1
    assert result.details["assets"] == 1


def test_since_overrides_the_floor_and_the_first_transaction(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """``--since`` is an instruction: it wins over the derived start and the floor."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2024-03-05", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[("2026-09-10", 1.0)])

    ctx = make_ctx(sync_overrides=FLOOR, since="2014-01-01")
    asyncio.run(PricesJob(resolve=lambda a: source).run(ctx))

    assert source.history_calls == [(etf, "2014-01-01", "2026-09-10")]


def test_latest_tops_up_a_stale_history(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(
        points=[("2026-09-08", 70.0)], latest_point=("2026-09-10", 72.84)
    )

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert source.latest_calls == [etf]
    assert result.rows_written == 2
    newest = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    assert newest == "2026-09-10"


def test_latest_is_not_called_when_history_already_reaches_today(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[("2026-09-10", 72.84)])

    asyncio.run(PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR)))

    assert source.latest_calls == []


def test_a_failing_latest_keeps_the_history_it_just_fetched(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(
        points=[("2026-09-08", 70.0)],
        latest_raises=RuntimeError(LEAKY_MESSAGE),
    )

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.rows_written == 1
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1
    reason = result.details["latest_failures"]["etf:IJKL"]  # type: ignore[index]
    assert "SUPERSECRET" not in reason
    assert "failures" not in result.details


def test_a_window_that_returns_no_points_is_recorded_not_hidden(
    make_ctx: Callable[..., SyncContext], seed: Seeder
) -> None:
    """An endpoint that quietly stops answering must be visible in ``details``."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[])

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert result.status == "success"
    assert result.rows_written == 0
    assert result.details["no_points"] == ["etf:IJKL"]
    assert "failures" not in result.details


def test_a_corrected_backfill_replaces_the_stored_window(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    """``replace_from`` is the planned start, so a revised close wins."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    seed.price(asset_id=etf, date="2026-09-08", close=70.0, currency="EUR")
    source = StubSource(points=[("2026-09-08", 71.5), ("2026-09-10", 72.84)])

    asyncio.run(PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR)))

    stored = dict(conn.execute("SELECT date, close FROM prices").fetchall())
    assert stored == {"2026-09-08": 71.5, "2026-09-10": 72.84}


def test_dry_run_writes_nothing(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    source = StubSource(points=[("2026-09-10", 72.84)])

    ctx = make_ctx(sync_overrides=FLOOR, dry_run=True)
    result = asyncio.run(PricesJob(resolve=lambda a: source).run(ctx))

    assert source.history_calls, "a dry run still exercises the network path"
    assert result.rows_written == 0
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 0


def test_prices_job_is_a_job_with_the_registry_as_its_resolver() -> None:
    """The annotations are the assertion: mypy checks every ``Job`` member."""
    job: Job = PricesJob()
    stub: PriceSource = StubSource()

    assert isinstance(job, Job)
    assert isinstance(stub, PriceSource)
    assert job.name == "prices"
    assert PricesJob().resolve is source_for


def _abcd(seed: Seeder) -> int:
    """An ETF bought before a 1:80 split, with old-unit closes stored."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="ABCD",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(
        asset_id=etf,
        date="2026-08-03",
        type=TxType.BUY,
        amount=700.0,
        quantity=2.0,
        price=350.0,
    )
    for day in ("2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06"):
        seed.price(asset_id=etf, date=day, close=360.0, currency="EUR")
    # The tail was topped up after the split, already in new units.
    seed.price(asset_id=etf, date="2026-08-07", close=4.4, currency="EUR")
    return etf


#: What the source now says: every day in new units.
RESCALED = [
    ("2026-08-03", 4.5),
    ("2026-08-04", 4.5),
    ("2026-08-05", 4.5),
    ("2026-08-06", 4.5),
    ("2026-08-07", 4.4),
    ("2026-09-10", 4.7),
]


def test_a_rescaled_history_is_replaced_and_its_split_recorded(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = _abcd(seed)
    source = StubSource(name="justetf", points=RESCALED)

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    # The fetch reaches back to the first stored day, not just the tail.
    assert source.history_calls == [(etf, "2026-08-03", "2026-09-10")]
    stored = dict(conn.execute("SELECT date, close FROM prices").fetchall())
    assert stored == dict(RESCALED)
    splits = conn.execute("SELECT date, ratio, source FROM splits").fetchall()
    assert [tuple(row) for row in splits] == [("2026-08-07", 80.0, "detected:justetf")]
    info = result.details["rescaled"]["etf:ABCD"]
    assert info["ratio"] == 80.0
    assert info["split"] == "recorded 80 on 2026-08-07"


def test_a_split_already_recorded_is_not_recorded_twice(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = _abcd(seed)
    conn.execute(
        "INSERT INTO splits (asset_id, date, ratio, source) "
        "VALUES (?, '2026-08-06', 80, 'manual')",
        (etf,),
    )
    source = StubSource(name="justetf", points=RESCALED)

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert conn.execute("SELECT COUNT(*) FROM splits").fetchone()[0] == 1
    info = result.details["rescaled"]["etf:ABCD"]
    assert info["split"] == "already recorded on 2026-08-06"


def test_a_rescale_on_a_dry_run_is_reported_but_not_written(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    _abcd(seed)
    source = StubSource(name="justetf", points=RESCALED)

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(
            make_ctx(sync_overrides=FLOOR, dry_run=True)
        )
    )

    assert result.details["rescaled"]["etf:ABCD"]["ex_date"] == "2026-08-07"
    assert conn.execute("SELECT COUNT(*) FROM splits").fetchone()[0] == 0
    assert conn.execute("SELECT MAX(close) FROM prices").fetchone()[0] == 360.0


def test_without_a_rescale_the_reach_back_rewrites_nothing_old(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    """The overlap is fetched to be checked; a revised old close is left alone."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    seed.price(asset_id=etf, date="2026-09-01", close=70.0, currency="EUR")
    seed.price(asset_id=etf, date="2026-09-08", close=70.0, currency="EUR")
    source = StubSource(
        points=[("2026-09-01", 70.5), ("2026-09-08", 71.0), ("2026-09-10", 72.0)]
    )

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    assert source.history_calls == [(etf, "2026-09-01", "2026-09-10")]
    assert "rescaled" not in result.details
    stored = dict(conn.execute("SELECT date, close FROM prices").fetchall())
    assert stored == {"2026-09-01": 70.0, "2026-09-08": 71.0, "2026-09-10": 72.0}


def test_a_rescale_that_is_no_split_is_reported_and_history_kept(
    make_ctx: Callable[..., SyncContext], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="IJKL",
        price_source=PriceSourceKind.JUSTETF,
    )
    seed.tx(asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=10.0)
    old = ("2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04")
    for day in old:
        seed.price(asset_id=etf, date=day, close=120.0, currency="EUR")
    source = StubSource(points=[(day, 100.0) for day in old] + [("2026-09-10", 101.0)])

    result = asyncio.run(
        PricesJob(resolve=lambda a: source).run(make_ctx(sync_overrides=FLOOR))
    )

    info = result.details["rescaled"]["etf:IJKL"]
    assert info["ratio"] is None
    assert "history left as stored" in str(info["split"])
    stored = dict(conn.execute("SELECT date, close FROM prices").fetchall())
    # Only the planned window (from the last stored day) is written.
    assert stored == {day: 120.0 for day in old[:-1]} | {
        "2026-09-04": 100.0,
        "2026-09-10": 101.0,
    }
    assert conn.execute("SELECT COUNT(*) FROM splits").fetchone()[0] == 0
