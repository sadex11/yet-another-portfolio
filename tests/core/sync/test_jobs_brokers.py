"""One job wrapper for every broker importer."""

import asyncio
import logging
import sqlite3

import pytest

from yap.core.models import (
    AssetClass,
    LedgerRecord,
    NewAsset,
    PricePoint,
    PriceSource as PriceSourceKind,
    TxType,
)
from yap.core.sync.jobs_brokers import BrokerJob
from yap.core.sync.orchestrator import Job
from tests.core.conftest import Seeder

ASSET = NewAsset(
    asset_class=AssetClass.CRYPTO,
    identifier="BTC",
    currency="USD",
    price_source=PriceSourceKind.YFINANCE,
    source_ref="BTC-USD",
)

#: A message shaped like the ones an HTTP client raises: the credential lives in
#: the query string, which is exactly what must never reach a log line.
LEAKY_MESSAGE = (
    "GET https://ndcdyn.example/FlexWebService/GetStatement?t=SUPERSECRET failed"
)


def record(external_id: str, date: str = "2026-09-08") -> LedgerRecord:
    # LedgerRecord has no `source`; ledger.upsert_records stamps it.
    return LedgerRecord(
        asset=ASSET,
        date=date,
        type=TxType.BUY,
        amount=-1000.0,
        currency="CZK",
        external_id=external_id,
        quantity=0.001,
        price=1_000_000.0,
    )


class StubImporter:
    name = "stub"
    asset_class = AssetClass.CRYPTO
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.CRYPTO,)
    sources: tuple[str, ...] = ("stub", "legacy:crypto")

    def __init__(self, records=None, snapshots=None, raises=None) -> None:
        self._records = records if records is not None else [record("t1")]
        self._snapshots = snapshots
        self._raises = raises
        self.order: list[str] = []
        self.since_seen: list[str | None] = []

    async def fetch(self, ctx, since):
        self.order.append("fetch")
        self.since_seen.append(since)
        if self._raises is not None:
            raise self._raises
        return list(self._records)

    async def snapshots(self, ctx):
        self.order.append("snapshots")
        return list(self._snapshots or [])


class NoSnapshotImporter:
    """A broker with no balances endpoint: no ``snapshots`` attribute at all."""

    name = "no-snap"
    asset_class = AssetClass.CRYPTO
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.CRYPTO,)
    sources: tuple[str, ...] = ("no-snap",)

    async def fetch(self, ctx, since):
        return [record("n1")]


class DetailedImporter:
    """Mimics ``IbkrImporter``: every ``fetch`` *rebinds* ``details``.

    A job that captured ``importer.details`` before awaiting ``fetch`` would
    report the dict this was constructed with, which is why the stale marker is
    here and why the real keys only appear once ``fetch`` has run.
    """

    name = "detailed"
    asset_class = AssetClass.ETF
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.ETF,)
    sources: tuple[str, ...] = ("detailed",)

    def __init__(self, records=None) -> None:
        self._records = records if records is not None else []
        self.details: dict[str, object] = {"stale": ["read before fetch"]}

    async def fetch(self, ctx, since):
        self.details = {
            "missing_sections": ["cash_transactions"],
            "missing_columns": ["TradeID"],
            "no_records": ["trades"],
            "skipped_rows": ["trades[3]: no ISIN"],
        }
        return list(self._records)


class TwoPhaseImporter:
    """Records a finding in each phase, and *rebinds* ``details`` in the second.

    The Coinmate importer sets ``no_balance``/``zero_balance`` while
    snapshotting -- the "the wallet reports nothing" case -- so a job that
    copied ``details`` only after ``fetch`` would journal ``snapshots: 0`` with
    nothing beside it saying why. Rebinding is the harsher shape of the same
    contract: what the first phase recorded must survive it.
    """

    name = "two-phase"
    asset_class = AssetClass.CRYPTO
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.CRYPTO,)
    sources: tuple[str, ...] = ("two-phase",)

    def __init__(self) -> None:
        self.details: dict[str, object] = {"stale": ["read before fetch"]}

    async def fetch(self, ctx, since):
        self.details = {"missing_columns": ["TradeID"]}
        return []

    async def snapshots(self, ctx):
        self.details = {"no_balance": ["BTC"], "zero_balance": ["ETH"]}
        return []


class TwoClassImporter:
    """One saved query covering two classes, as the IBKR Flex query does."""

    name = "two-class"
    asset_class = AssetClass.ETF
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.ETF, AssetClass.STOCK)
    sources: tuple[str, ...] = ("two-class",)

    def __init__(self) -> None:
        self.since_seen: list[str | None] = []

    async def fetch(self, ctx, since):
        self.since_seen.append(since)
        return []


def test_job_name_comes_from_the_importer() -> None:
    assert BrokerJob(importer=StubImporter()).name == "stub"


def test_broker_job_is_a_job() -> None:
    """The annotation is the assertion: ``Job.name`` is a *settable* member.

    A read-only property does not satisfy one, so mypy is what keeps the job
    registry (which is typed ``Callable[[SyncContext], Job]``) buildable.
    """
    job: Job = BrokerJob(importer=StubImporter())

    assert isinstance(job, Job)
    assert job.name == "stub"


def test_records_are_written_through_the_ledger(
    make_ctx, conn: sqlite3.Connection
) -> None:
    importer = StubImporter(records=[record("t1"), record("t2")])

    result = asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert result.status == "success"
    assert result.rows_written == 2
    assert result.details["inserted"] == 2
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 2


def test_re_running_inserts_nothing(make_ctx, conn: sqlite3.Connection) -> None:
    ctx = make_ctx()
    job = BrokerJob(importer=StubImporter(records=[record("t1")]))

    asyncio.run(job.run(ctx))
    second = asyncio.run(
        BrokerJob(importer=StubImporter(records=[record("t1")])).run(ctx)
    )

    assert second.details["inserted"] == 0
    assert second.details["skipped"] == 1
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1


def test_the_cursor_defaults_to_a_year_back(make_ctx) -> None:
    importer = StubImporter()

    asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert importer.since_seen == ["2025-09-10"]


def test_the_cursor_uses_the_last_imported_date(make_ctx, seed: Seeder) -> None:
    asset_id = seed.asset(asset_class=AssetClass.CRYPTO, identifier="BTC")
    seed.tx(
        asset_id=asset_id,
        date="2026-08-01",
        type=TxType.BUY,
        amount=1.0,
        currency="CZK",
        source="stub",
    )
    importer = StubImporter()

    asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert importer.since_seen == ["2026-08-01"]


def test_the_cursor_takes_the_earliest_class_not_the_latest(
    make_ctx, seed: Seeder
) -> None:
    """A class that lags decides the cursor; the later one would skip its gap."""
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL")
    stock = seed.asset(asset_class=AssetClass.STOCK, identifier="PEN.WA")
    for asset_id, date in ((etf, "2026-09-01"), (stock, "2026-06-30")):
        seed.tx(
            asset_id=asset_id,
            date=date,
            type=TxType.BUY,
            amount=1.0,
            source="two-class",
        )
    importer = TwoClassImporter()

    asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert importer.since_seen == ["2026-06-30"]


def test_an_explicit_since_wins(make_ctx) -> None:
    importer = StubImporter()

    asyncio.run(BrokerJob(importer=importer).run(make_ctx(since="2020-01-01")))

    assert importer.since_seen == ["2020-01-01"]


def test_snapshots_run_after_fetch_and_are_written_to_prices(
    make_ctx, conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO,
        identifier="COINMATE_CZK",
        currency="CZK",
        price_source=PriceSourceKind.SNAPSHOT,
    )
    importer = StubImporter(
        snapshots=[
            PricePoint(
                asset_id=asset_id,
                date="2026-09-10",
                close=1234.5,
                currency="CZK",
                source="stub",
            )
        ]
    )

    result = asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert importer.order == ["fetch", "snapshots"]
    assert result.details["snapshots"] == 1
    assert result.rows_written == 2, "one transaction plus one price row"
    assert conn.execute("SELECT close FROM prices").fetchone()[0] == 1234.5


def test_a_second_run_corrects_the_day_it_already_snapshotted(
    make_ctx, conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A balance read twice in a day is a correction, not a duplicate.

    Written without a replace window the second read is skipped, and the
    morning's stale balance stands with nothing saying the newer one was
    dropped. The window is bounded by the snapshot's own dates, so the days
    around it keep what they have.
    """
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO,
        identifier="COINMATE_CZK",
        currency="CZK",
        price_source=PriceSourceKind.SNAPSHOT,
    )
    seed.price(asset_id=asset_id, date="2026-09-01", close=900.0, currency="CZK")
    seed.price(asset_id=asset_id, date="2026-09-11", close=1100.0, currency="CZK")

    def balance(close: float) -> PricePoint:
        return PricePoint(
            asset_id=asset_id,
            date="2026-09-10",
            close=close,
            currency="CZK",
            source="stub",
        )

    ctx = make_ctx()
    asyncio.run(
        BrokerJob(importer=StubImporter(records=[], snapshots=[balance(1000.0)])).run(
            ctx
        )
    )
    second = asyncio.run(
        BrokerJob(importer=StubImporter(records=[], snapshots=[balance(1234.5)])).run(
            ctx
        )
    )

    assert second.rows_written == 1
    stored = [
        tuple(row)
        for row in conn.execute("SELECT date, close FROM prices ORDER BY date")
    ]
    assert stored == [
        ("2026-09-01", 900.0),
        ("2026-09-10", 1234.5),
        ("2026-09-11", 1100.0),
    ]


def test_a_class_that_was_never_imported_resets_the_cursor(
    make_ctx, seed: Seeder
) -> None:
    """A class with no rows at all lags the most; it must not inherit a date.

    Dropping it from the comparison would hand it the other class's recent
    cursor, and its own older history would never be asked for.
    """
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL")
    seed.tx(
        asset_id=etf,
        date="2026-09-01",
        type=TxType.BUY,
        amount=1.0,
        source="two-class",
    )
    importer = TwoClassImporter()  # STOCK has never been imported

    asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert importer.since_seen == ["2025-09-10"]


def test_a_dry_run_reports_what_it_would_have_inserted(
    make_ctx, conn: sqlite3.Connection
) -> None:
    """Reporting nothing is the one thing a dry run must not do."""
    asyncio.run(
        BrokerJob(importer=StubImporter(records=[record("t1")])).run(make_ctx())
    )

    result = asyncio.run(
        BrokerJob(importer=StubImporter(records=[record("t1"), record("t2")])).run(
            make_ctx(dry_run=True)
        )
    )

    assert result.details["records"] == 2
    assert result.details["would_insert"] == 1, "t1 is already stored"
    assert result.rows_written == 0
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1


def test_an_importer_without_snapshots_is_fine(make_ctx) -> None:
    result = asyncio.run(BrokerJob(importer=NoSnapshotImporter()).run(make_ctx()))

    assert result.status == "success"
    assert "snapshots" not in result.details


def test_an_importer_error_propagates_to_the_orchestrator_guard(make_ctx) -> None:
    job = BrokerJob(importer=StubImporter(raises=RuntimeError("login failed")))

    with pytest.raises(RuntimeError, match="login failed"):
        asyncio.run(job.run(make_ctx()))


def test_the_logged_failure_carries_no_query_string(
    make_ctx, caplog: pytest.LogCaptureFixture
) -> None:
    job = BrokerJob(importer=StubImporter(raises=RuntimeError(LEAKY_MESSAGE)))
    ctx = make_ctx()

    with caplog.at_level(logging.WARNING, logger=ctx.log.name):
        with pytest.raises(RuntimeError):
            asyncio.run(job.run(ctx))

    assert "SUPERSECRET" not in caplog.text
    assert "<redacted>" in caplog.text


def test_dry_run_writes_nothing(make_ctx, conn: sqlite3.Connection) -> None:
    result = asyncio.run(BrokerJob(importer=StubImporter()).run(make_ctx(dry_run=True)))

    assert result.rows_written == 0
    assert result.details["records"] == 1
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def test_the_importer_details_are_merged_and_read_after_fetch(make_ctx) -> None:
    """A half-configured Flex query has to be visible in ``sync_runs.details``."""
    importer = DetailedImporter(records=[record("d1")])

    result = asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert result.status == "success"
    assert result.details["missing_sections"] == ["cash_transactions"]
    assert result.details["missing_columns"] == ["TradeID"]
    assert result.details["no_records"] == ["trades"]
    assert result.details["skipped_rows"] == ["trades[3]: no ISIN"]
    assert "stale" not in result.details, "details were captured before fetch()"
    assert result.details["records"] == 1


def test_details_recorded_while_snapshotting_reach_the_result_too(
    make_ctx,
) -> None:
    """Both phases are journalled, and the second merge drops nothing."""
    importer = TwoPhaseImporter()

    result = asyncio.run(BrokerJob(importer=importer).run(make_ctx()))

    assert result.details["missing_columns"] == ["TradeID"], "recorded by fetch()"
    assert result.details["no_balance"] == ["BTC"], "recorded by snapshots()"
    assert result.details["zero_balance"] == ["ETH"]
    assert result.details["snapshots"] == 0
    assert result.details["records"] == 0
    assert "stale" not in result.details


def test_an_import_with_no_records_is_a_visible_success(
    make_ctx, conn: sqlite3.Connection, caplog: pytest.LogCaptureFixture
) -> None:
    """Zero records is not an error -- but it must never be silent either."""
    ctx = make_ctx()

    with caplog.at_level(logging.WARNING, logger=ctx.log.name):
        result = asyncio.run(BrokerJob(importer=StubImporter(records=[])).run(ctx))

    assert result.status == "success"
    assert result.rows_written == 0
    assert result.details["records"] == 0
    assert "inserted" not in result.details
    assert "no records" in caplog.text
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


class MetadataImporter(StubImporter):
    """Reports a metadata refresh for an asset the ledger already holds."""

    def __init__(self, asset_id: int) -> None:
        super().__init__(records=[record("m1")])
        self.asset_updates = {asset_id: {"isin": "XX0000000001", "extra": {"k": 1}}}


def test_asset_updates_are_applied_after_the_records(
    make_ctx, conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(asset_class=AssetClass.CRYPTO, identifier="ETH")
    conn.commit()

    asyncio.run(BrokerJob(importer=MetadataImporter(asset_id)).run(make_ctx()))

    row = conn.execute(
        "SELECT isin, extra FROM assets WHERE id = ?", (asset_id,)
    ).fetchone()
    assert (row["isin"], row["extra"]) == ("XX0000000001", '{"k": 1}')


def test_asset_updates_are_not_applied_on_a_dry_run(
    make_ctx, conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(asset_class=AssetClass.CRYPTO, identifier="ETH")
    conn.commit()

    asyncio.run(
        BrokerJob(importer=MetadataImporter(asset_id)).run(make_ctx(dry_run=True))
    )

    row = conn.execute("SELECT isin FROM assets WHERE id = ?", (asset_id,)).fetchone()
    assert row["isin"] is None
