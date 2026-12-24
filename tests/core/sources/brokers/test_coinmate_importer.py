"""Coinmate: BUY + SELL + fees, the ``extra.ts`` cursor, and the CZK snapshot.

The cursor is what these tests are really about. A Coinmate sync resumes from
``max(extra.ts) + 1`` over the importer's own rows *and* the rows the legacy
migration wrote as ``legacy:crypto``, so the first real sync has to continue
where the migrated history ends -- not re-read everything, and not step over
the gap between the two.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from yap.core import ledger
from yap.core.config import Config, ConfigError
from yap.core.models import AssetClass
from yap.core.models import PriceSource as PriceSourceKind
from yap.core.models import TxType
from yap.core.repositories import assets as assets_repo
from yap.core.sources.base import BrokerImporter, SnapshotImporter
from yap_ext.coinmate.sync import (
    CoinmateConfig,
    ALREADY_IN_LEDGER,
    LEGACY_SOURCE,
    SNAPSHOT_IDENTIFIER,
    CoinmateClient,
    CoinmateImporter,
    build,
    cursor_timestamp,
)
from tests.core.conftest import Seeder
from tests.core.fakes import FakeCtx, FakeFetch, http_fixture

CONFIG = CoinmateConfig(
    client_id="12345", public_key="PUB", private_key="PRIV", pairs=("BTC_CZK",)
)
#: The newest ``createdTimestamp`` in ``coinmate_trade_history.json``.
FIXTURE_LAST_TS = 1762560000000
#: 2025-09-25T00:00:00Z, the midnight the date fallback converts to.
MIDNIGHT_2025_09_25 = 1758758400000

#: ``extra`` exactly as ``migrate_legacy`` writes it for a crypto row: legacy
#: ``crypto.date`` is a datetime TEXT, pinned by
#: ``tests/core/test_migrate_legacy_tables.py``. The old importer built it with
#: ``pd.to_datetime(createdTimestamp, unit="ms")``, so it is UTC and converts
#: back to the millisecond it came from.
MIGRATED_TS = "2025-09-25 10:49:45.128000"
MIGRATED_MS = 1758797385128
MIGRATED_EXTRA: dict[str, object] = {"ts": MIGRATED_TS, "order_id": "900123"}

#: A trade whose price cannot be read: the client accepts the row (it has a
#: ``transactionId`` to page on), the parser drops it and says why.
UNREADABLE_TRADE = json.dumps(
    {
        "error": False,
        "data": [
            {
                "transactionId": 18320011,
                "createdTimestamp": 1758758461000,
                "currencyPair": "BTC_CZK",
                "type": "BUY",
                "price": "abc",
                "amount": 0.0021,
                "fee": 11.97,
            }
        ],
    }
)
EMPTY_PAGE = json.dumps({"error": False, "data": []})
ZERO_BALANCE = json.dumps({"error": False, "data": {"CZK": {"balance": 0.0}}})
NO_CZK_BALANCE = json.dumps({"error": False, "data": {"BTC": {"balance": 0.5}}})


class DryRunCtx(FakeCtx):
    """A context carrying the ``dry_run`` flag ``SyncContext`` sets."""

    dry_run = True


def importer(config: CoinmateConfig = CONFIG) -> CoinmateImporter:
    """An importer whose client signs with a fixed nonce and never dials out."""
    return CoinmateImporter(
        config=config,
        client=CoinmateClient("12345", "PUB", "PRIV", nonce_fn=lambda: 1),
    )


def ctx_for(core_db: Path, fetch: FakeFetch) -> FakeCtx:
    """A ``SourceCtx`` that can also ``connect()`` to the temporary database."""
    return FakeCtx(fetch, today="2026-09-10", db_path=core_db)


def seed_trade(seed: Seeder, *, source: str, extra: dict[str, object]) -> None:
    """One crypto BUY from ``source``, carrying whatever ``extra`` says."""
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO, identifier="BTC", currency="CZK"
    )
    seed.tx(
        asset_id=asset_id,
        date="2025-09-25",
        type=TxType.BUY,
        amount=1.0,
        currency="CZK",
        source=source,
        extra=extra,
    )


def sent(fetch: FakeFetch, index: int = 0) -> dict[str, object]:
    """The form fields of the ``index``-th signed POST."""
    data = fetch.calls[index][2]["data"]
    assert isinstance(data, dict)
    return data


# --- the protocol ----------------------------------------------------------


def test_the_importer_satisfies_the_snapshot_importer_protocol() -> None:
    # Annotated, so mypy checks the conformance and not only ``isinstance``.
    broker: BrokerImporter = importer()
    snapshotting: SnapshotImporter = importer()

    assert isinstance(broker, BrokerImporter)
    assert isinstance(snapshotting, SnapshotImporter)


def test_the_importer_owns_the_legacy_source_too() -> None:
    # The migrated rows are the only history there is, so an importer that did
    # not claim them would re-read five years of trades on its first run.
    assert importer().name == "coinmate"
    assert importer().asset_class is AssetClass.CRYPTO
    assert importer().cursor_classes == (AssetClass.CRYPTO,)
    assert importer().sources == ("coinmate", LEGACY_SOURCE)


# --- the cursor ------------------------------------------------------------


def test_cursor_timestamp_reads_extra_ts_and_adds_one(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed_trade(seed, source="coinmate", extra={"ts": 1758758461000})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) == 1758758461001


def test_cursor_timestamp_continues_from_the_migrated_rows(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    # Nothing has been synced yet: the migration's rows are the whole history,
    # and they carry ``extra.ts`` as the datetime STRING legacy ``crypto.date``
    # held -- not the milliseconds this importer's own rows carry.
    seed_trade(seed, source=LEGACY_SOURCE, extra=MIGRATED_EXTRA)

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) == MIGRATED_MS + 1


def test_cursor_timestamp_compares_the_two_ts_shapes(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    # A string from the migration and milliseconds from this importer have to
    # be comparable, or the newer of the two cannot be found.
    seed_trade(seed, source=LEGACY_SOURCE, extra=MIGRATED_EXTRA)
    seed_trade(seed, source="coinmate", extra={"ts": 1735689600000})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) == MIGRATED_MS + 1


def test_cursor_timestamp_reads_a_ts_stored_as_a_float(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed_trade(seed, source="coinmate", extra={"ts": 1758758461000.0})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) == 1758758461001


def test_cursor_timestamp_is_none_without_any_rows(conn: sqlite3.Connection) -> None:
    assert cursor_timestamp(conn, ("coinmate",)) is None


def test_cursor_timestamp_is_none_when_extra_carries_no_ts(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed_trade(seed, source="coinmate", extra={"order_id": "1"})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) is None


def test_cursor_timestamp_is_none_when_ts_is_not_a_timestamp(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    # No cursor, not a number salvaged out of the text: reading "2026" (or 0)
    # out of it would send ``timestampFrom`` to 1970 and say nothing about it.
    seed_trade(seed, source=LEGACY_SOURCE, extra={"ts": "not a timestamp"})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) is None


def test_cursor_timestamp_ignores_rows_from_other_sources(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed_trade(seed, source="broker_x", extra={"ts": 1999999999000})

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) is None


def test_cursor_timestamp_ignores_rows_of_another_asset_class(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(asset_class=AssetClass.ETF, identifier="WRLD.DE")
    seed.tx(
        asset_id=asset_id,
        date="2025-09-25",
        type=TxType.BUY,
        amount=1.0,
        source="coinmate",
        extra={"ts": 1999999999000},
    )

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) is None


def test_cursor_timestamp_without_sources_is_none(conn: sqlite3.Connection) -> None:
    # An empty ``IN ()`` is not valid SQL; it must not reach SQLite at all.
    assert cursor_timestamp(conn, ()) is None


# --- fetch -----------------------------------------------------------------


def test_fetch_returns_buys_sells_and_fees(core_db: Path) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    records = asyncio.run(importer().fetch(ctx_for(core_db, fetch), "2025-09-25"))

    types = [r.type for r in records]
    assert types.count(TxType.BUY) == 2
    assert types.count(TxType.SELL) == 1
    assert types.count(TxType.FEE) == 3, "fees must become their own rows"
    assert {r.asset.asset_class for r in records} == {AssetClass.CRYPTO}


def test_fetch_keeps_the_namespaced_external_ids(core_db: Path) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    records = asyncio.run(importer().fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert "trade:18320011" in {r.external_id for r in records}
    assert "fee:18320011" in {r.external_id for r in records}


def test_fetch_uses_the_stored_cursor(core_db: Path, seed: Seeder) -> None:
    seed_trade(seed, source="coinmate", extra={"ts": 1758758461000})
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    asyncio.run(importer().fetch(ctx_for(core_db, fetch), "2020-01-01"))

    assert sent(fetch)["timestampFrom"] == 1758758461001


def test_fetch_resumes_where_the_migrated_history_ends(
    core_db: Path, seed: Seeder
) -> None:
    # The crux: the first real sync after the migration must ask for the trades
    # *after* the last migrated one -- not the whole history, and not the
    # window since ``since``, which would step over everything in between. The
    # row is shaped exactly as the migration writes it.
    seed_trade(seed, source=LEGACY_SOURCE, extra=MIGRATED_EXTRA)
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    asyncio.run(importer().fetch(ctx_for(core_db, fetch), "2026-09-01"))

    assert sent(fetch)["timestampFrom"] == MIGRATED_MS + 1


def test_fetch_falls_back_to_since_when_nothing_is_stored(core_db: Path) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    asyncio.run(importer().fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert sent(fetch)["timestampFrom"] == MIDNIGHT_2025_09_25


def test_fetch_asks_for_everything_when_there_is_no_cursor_at_all(
    core_db: Path,
) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])

    asyncio.run(importer().fetch(ctx_for(core_db, fetch), None))

    assert "timestampFrom" not in sent(fetch)


def test_a_row_without_ts_falls_back_and_says_so(
    core_db: Path, seed: Seeder, caplog: pytest.LogCaptureFixture
) -> None:
    # Rows exist but none carries the cursor, so the run silently degrades from
    # a millisecond cursor to a date one. That is a gap worth naming.
    seed_trade(seed, source="coinmate", extra={"order_id": "1"})
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    log = logging.getLogger("yap.test.coinmate")
    imp = importer()

    with caplog.at_level(logging.WARNING, logger=log.name):
        asyncio.run(imp.fetch(FakeCtx(fetch, db_path=core_db, log=log), "2025-09-25"))

    assert sent(fetch)["timestampFrom"] == MIDNIGHT_2025_09_25
    assert imp.details["cursor_fallback"] == "2025-09-25"
    assert "extra.ts" in caplog.text


def test_an_unreadable_ts_falls_back_and_says_so(
    core_db: Path, seed: Seeder, caplog: pytest.LogCaptureFixture
) -> None:
    # A ``ts`` that is neither milliseconds nor a datetime is no cursor at all.
    # Salvaging a number out of it would send ``timestampFrom`` to 1970 and
    # report *that* as the cursor, so the whole history would be re-fetched
    # with nothing in the run to say why.
    seed_trade(seed, source=LEGACY_SOURCE, extra={"ts": "not a timestamp"})
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    log = logging.getLogger("yap.test.coinmate")
    imp = importer()

    with caplog.at_level(logging.WARNING, logger=log.name):
        asyncio.run(imp.fetch(FakeCtx(fetch, db_path=core_db, log=log), "2025-09-25"))

    assert sent(fetch)["timestampFrom"] == MIDNIGHT_2025_09_25
    assert imp.details["cursor_fallback"] == "2025-09-25"
    assert "extra.ts" in caplog.text


def test_fetch_reports_the_cursor_it_used(core_db: Path) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    imp = importer()

    asyncio.run(imp.fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert imp.details["timestamp_from"] == MIDNIGHT_2025_09_25


def test_fetch_asks_for_every_configured_pair(core_db: Path) -> None:
    two_pairs = replace(CONFIG, pairs=("BTC_CZK", "ETH_CZK"))
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")] * 2)

    asyncio.run(importer(two_pairs).fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert [sent(fetch, i)["currencyPair"] for i in (0, 1)] == ["BTC_CZK", "ETH_CZK"]


def test_an_empty_pair_is_recorded_not_hidden(core_db: Path) -> None:
    fetch = FakeFetch([EMPTY_PAGE])
    imp = importer()

    records = asyncio.run(imp.fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert records == []
    assert imp.details["no_records"] == ["BTC_CZK"]


def test_skipped_rows_are_surfaced_for_the_broker_job_to_report(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fetch = FakeFetch([UNREADABLE_TRADE])
    log = logging.getLogger("yap.test.coinmate")
    imp = importer()

    with caplog.at_level(logging.WARNING, logger=log.name):
        records = asyncio.run(
            imp.fetch(FakeCtx(fetch, db_path=core_db, log=log), "2025-09-25")
        )

    assert records == []
    assert imp.details["skipped_rows"] == [
        "BTC_CZK[0]: 18320011: unparsable amount: 'abc'"
    ]
    assert "18320011" in caplog.text


def test_details_describe_the_last_fetch_only(core_db: Path) -> None:
    imp = importer()
    asyncio.run(imp.fetch(ctx_for(core_db, FakeFetch([EMPTY_PAGE])), "2025-09-25"))

    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    asyncio.run(imp.fetch(ctx_for(core_db, fetch), "2025-09-25"))

    assert "no_records" not in imp.details, "the previous run's gaps do not linger"


def test_a_second_sync_over_the_same_history_inserts_nothing(
    core_db: Path, conn: sqlite3.Connection
) -> None:
    body = http_fixture("coinmate_trade_history.json")
    fetch = FakeFetch([body, body])
    ctx = ctx_for(core_db, fetch)

    first = ledger.upsert_records(
        conn, asyncio.run(importer().fetch(ctx, "2025-09-25")), source="coinmate"
    )
    second = ledger.upsert_records(
        conn, asyncio.run(importer().fetch(ctx, "2025-09-25")), source="coinmate"
    )

    assert first.inserted == 6, "three trades and their three fees"
    assert (second.inserted, second.skipped_duplicates) == (0, 6)


def test_the_stored_rows_carry_the_cursor_the_next_run_reads(
    core_db: Path, conn: sqlite3.Connection
) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    ctx = ctx_for(core_db, fetch)
    records = asyncio.run(importer().fetch(ctx, "2025-09-25"))

    ledger.upsert_records(conn, records, source="coinmate")

    assert cursor_timestamp(conn, ("coinmate", LEGACY_SOURCE)) == FIXTURE_LAST_TS + 1


# --- the migration overlap --------------------------------------------------
#
# The bug this guards against was measured on a contaminated database: the
# ``LEGACY_SOURCE`` constant used to read ``"legacy:crypto"`` (an
# ``external_id`` prefix, not the ``source`` column ``migrate_legacy`` writes,
# which is always ``"legacy"``), so the cursor never saw the migrated trades
# and a live sync re-fetched -- and re-imported under fresh ``trade:``/``fee:``
# ids -- every BUY/SELL the migration had already carried over. Every test
# below seeds the migrated row exactly as ``migrate_legacy`` would have.


def _seed_migrated_trade(
    seed: Seeder,
    asset_id: int,
    *,
    date: str,
    kind: TxType,
    quantity: float,
    price: float,
    external_id: str,
) -> None:
    """One BTC BUY/SELL, shaped exactly as ``migrate_legacy._migrate_crypto`` writes it."""
    seed.tx(
        asset_id=asset_id,
        date=date,
        type=kind,
        amount=quantity * price,
        quantity=quantity,
        price=price,
        currency="CZK",
        source=LEGACY_SOURCE,
        external_id=external_id,
    )


def test_trades_the_legacy_migration_already_holds_are_not_imported_again(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    # All three trades in the fixture are already in the ledger under legacy
    # ids; only their fees -- which the legacy database never recorded -- are
    # genuinely new.
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO, identifier="BTC", currency="CZK"
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-09-25",
        kind=TxType.BUY,
        quantity=0.0021,
        price=2280000.0,
        external_id="legacy:crypto:1",
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-10-08",
        kind=TxType.BUY,
        quantity=0.0013,
        price=2311500.0,
        external_id="legacy:crypto:2",
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-11-08",
        kind=TxType.SELL,
        quantity=0.0009,
        price=2402000.0,
        external_id="legacy:crypto:3",
    )
    conn.commit()
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    imp = importer()

    records = asyncio.run(imp.fetch(ctx_for(core_db, fetch), None))

    assert [r.type for r in records] == [TxType.FEE, TxType.FEE, TxType.FEE], (
        "the three trades are already in the ledger; only their fees, which "
        "the legacy database never recorded, are genuinely new"
    )
    assert imp.details[ALREADY_IN_LEDGER] == 3


def test_a_genuinely_new_trade_survives_alongside_duplicates(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    # Only the two BUYs were migrated; the SELL -- and every fee -- is new.
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO, identifier="BTC", currency="CZK"
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-09-25",
        kind=TxType.BUY,
        quantity=0.0021,
        price=2280000.0,
        external_id="legacy:crypto:1",
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-10-08",
        kind=TxType.BUY,
        quantity=0.0013,
        price=2311500.0,
        external_id="legacy:crypto:2",
    )
    conn.commit()
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    imp = importer()

    records = asyncio.run(imp.fetch(ctx_for(core_db, fetch), None))

    assert [r.external_id for r in records] == [
        "fee:18320011",
        "fee:18320042",
        "trade:18320117",
        "fee:18320117",
    ], "order is preserved; only the two migrated BUYs are dropped"
    assert imp.details[ALREADY_IN_LEDGER] == 2


def test_a_ledger_with_no_migrated_crypto_history_suppresses_nothing(
    core_db: Path,
) -> None:
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    imp = importer()

    records = asyncio.run(imp.fetch(ctx_for(core_db, fetch), None))

    assert len(records) == 6
    assert ALREADY_IN_LEDGER not in imp.details


def test_a_trade_past_the_watermark_is_left_to_the_external_id_dedupe(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    # An old migration plus a row this importer wrote itself on a later run.
    # The second must not be suppressed by value: past the watermark the
    # ledger's own (source, external_id) rule is the right and only one.
    asset_id = seed.asset(
        asset_class=AssetClass.CRYPTO, identifier="BTC", currency="CZK"
    )
    _seed_migrated_trade(
        seed,
        asset_id,
        date="2025-01-01",
        kind=TxType.BUY,
        quantity=0.0021,
        price=2280000.0,
        external_id="legacy:crypto:0",
    )
    seed.tx(
        asset_id=asset_id,
        date="2025-09-25",
        type=TxType.BUY,
        amount=0.0021 * 2280000.0,
        quantity=0.0021,
        price=2280000.0,
        currency="CZK",
        source="coinmate",
        external_id="trade:18320011",
    )
    conn.commit()
    fetch = FakeFetch([http_fixture("coinmate_trade_history.json")])
    imp = importer()

    records = asyncio.run(imp.fetch(ctx_for(core_db, fetch), None))

    assert "trade:18320011" in {r.external_id for r in records}
    assert ALREADY_IN_LEDGER not in imp.details


# --- snapshots -------------------------------------------------------------


def test_snapshots_create_the_czk_asset_and_report_the_balance(
    core_db: Path, conn: sqlite3.Connection
) -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")])

    points = asyncio.run(importer().snapshots(ctx_for(core_db, fetch)))

    asset = next(
        a for a in assets_repo.list_assets(conn) if a.identifier == SNAPSHOT_IDENTIFIER
    )
    assert asset.asset_class is AssetClass.CRYPTO
    assert asset.price_source is PriceSourceKind.SNAPSHOT
    assert asset.currency == "CZK"
    assert len(points) == 1
    assert (
        points[0].asset_id,
        points[0].date,
        points[0].close,
        points[0].currency,
    ) == (
        asset.id,
        "2026-09-10",
        1234.56,
        "CZK",
    )
    assert points[0].source == "coinmate"


def test_snapshots_reuse_the_asset_on_a_second_run(
    core_db: Path, conn: sqlite3.Connection
) -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")] * 2)
    ctx = ctx_for(core_db, fetch)

    asyncio.run(importer().snapshots(ctx))
    asyncio.run(importer().snapshots(ctx))

    matching = [
        a for a in assets_repo.list_assets(conn) if a.identifier == SNAPSHOT_IDENTIFIER
    ]
    assert len(matching) == 1


def test_snapshots_report_a_zero_balance_rather_than_nothing(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fetch = FakeFetch([ZERO_BALANCE])
    log = logging.getLogger("yap.test.coinmate")
    imp = importer()

    with caplog.at_level(logging.WARNING, logger=log.name):
        points = asyncio.run(imp.snapshots(FakeCtx(fetch, db_path=core_db, log=log)))

    assert [p.close for p in points] == [0.0], "an emptied account is recorded"
    assert imp.details["zero_balance"] == "CZK"
    assert "CZK" in caplog.text


def test_a_later_healthy_snapshot_forgets_the_empty_wallet(core_db: Path) -> None:
    # The importer outlives one run, and a wallet that was empty on Monday must
    # not still be reported empty on Tuesday.
    fetch = FakeFetch([ZERO_BALANCE, http_fixture("coinmate_balances.json")])
    ctx = ctx_for(core_db, fetch)
    imp = importer()

    asyncio.run(imp.snapshots(ctx))
    asyncio.run(imp.snapshots(ctx))

    assert "zero_balance" not in imp.details


def test_the_snapshot_phase_keeps_what_the_fetch_phase_recorded(
    core_db: Path,
) -> None:
    # Only its own keys: ``BrokerJob`` reads ``details`` again after
    # ``snapshots`` and merges, so wiping the dict here would lose the gaps the
    # fetch phase found in the same run.
    fetch = FakeFetch([EMPTY_PAGE, http_fixture("coinmate_balances.json")])
    ctx = ctx_for(core_db, fetch)
    imp = importer()

    asyncio.run(imp.fetch(ctx, "2025-09-25"))
    asyncio.run(imp.snapshots(ctx))

    assert imp.details["no_records"] == ["BTC_CZK"]


def test_a_missing_czk_balance_is_reported_not_written_as_zero(
    core_db: Path, conn: sqlite3.Connection, caplog: pytest.LogCaptureFixture
) -> None:
    # A wallet the payload does not mention is not a wallet holding nothing;
    # writing 0.0 would read as "emptied" for every day after it.
    fetch = FakeFetch([NO_CZK_BALANCE])
    log = logging.getLogger("yap.test.coinmate")
    imp = importer()

    with caplog.at_level(logging.WARNING, logger=log.name):
        points = asyncio.run(imp.snapshots(FakeCtx(fetch, db_path=core_db, log=log)))

    assert points == []
    assert imp.details["no_balance"] == "CZK"
    assert not [
        a for a in assets_repo.list_assets(conn) if a.identifier == SNAPSHOT_IDENTIFIER
    ]


def test_a_dry_run_creates_no_asset(core_db: Path, conn: sqlite3.Connection) -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")])

    points = asyncio.run(
        importer().snapshots(DryRunCtx(fetch, db_path=core_db, today="2026-09-10"))
    )

    assert points == [], "nothing to price until the asset exists"
    assert assets_repo.list_assets(conn) == []


def test_a_dry_run_still_prices_an_asset_that_already_exists(core_db: Path) -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")] * 2)
    asyncio.run(importer().snapshots(ctx_for(core_db, fetch)))

    points = asyncio.run(
        importer().snapshots(DryRunCtx(fetch, db_path=core_db, today="2026-09-10"))
    )

    assert [p.close for p in points] == [1234.56]


# --- the factory -----------------------------------------------------------


def test_build_requires_credentials(config: Config) -> None:
    without_coinmate = replace(config, sections={})

    with pytest.raises(ConfigError, match=r"\[coinmate\]"):
        build(FakeCtx(config=without_coinmate))


def test_build_reports_a_missing_config_section_without_crashing() -> None:
    with pytest.raises(ConfigError, match=r"\[coinmate\]"):
        build(FakeCtx(config=None))


def test_the_build_error_never_quotes_a_credential(config: Config) -> None:
    # Canaries, not credentials: long and distinctive, so a leak cannot hide.
    half_configured = replace(
        config,
        sections={
            "coinmate": {
                "client_id": "CANARYCLIENTID9001",
                "public_key": "CANARYPUBLICKEY9002",
            }
        },
    )

    with pytest.raises(ConfigError) as excinfo:
        build(FakeCtx(config=half_configured))

    assert "CANARY" not in str(excinfo.value)


def test_a_half_configured_importer_fails_without_quoting_the_half_it_has(
    core_db: Path,
) -> None:
    half_configured = CoinmateImporter(
        config=CoinmateConfig(
            client_id="CANARYCLIENTID9001", public_key="CANARYPUBLICKEY9002"
        )
    )

    with pytest.raises(ValueError) as excinfo:
        asyncio.run(
            half_configured.fetch(ctx_for(core_db, FakeFetch([])), "2025-09-25")
        )

    assert "CANARY" not in str(excinfo.value)


def test_build_returns_an_importer_when_the_section_is_filled(config: Config) -> None:
    built = build(FakeCtx(config=config))

    assert built.config.pairs == ("BTC_CZK", "ETH_CZK")
    assert built.client is None, "the client is built on first use"
