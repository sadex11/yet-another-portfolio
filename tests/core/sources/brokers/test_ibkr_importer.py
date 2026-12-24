"""The importer glues the handshake to the pure Flex parsers."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from yap.core import ledger
from yap.core.config import Config, ConfigError
from yap.core.models import AssetClass, TxType
from yap.core.repositories import assets as assets_repo
from yap.core.sources.base import BrokerImporter
from yap_ext.ibkr.sync import (
    IbConfig,
    ALREADY_IN_LEDGER,
    LEGACY_SOURCE,
    FlexError,
    IbkrImporter,
    build,
)
from tests.core.conftest import Seeder
from tests.core.fakes import FakeCtx, http_fixture

STATEMENT = http_fixture("ibkr_flex_statement.csv")
_LINES = STATEMENT.splitlines()
#: The trades section on its own: header plus its three rows.
TRADES_ONLY = "\n".join(_LINES[:4]) + "\n"
#: The Cash Transactions section on its own: header plus its two rows.
CASH_ONLY = "\n".join(_LINES[4:]) + "\n"
#: A trades header with no rows under it -- a period with no activity.
EMPTY_TRADES = _LINES[0] + "\n" + CASH_ONLY
#: One trade row whose Quantity cannot be read.
UNREADABLE_TRADE = (
    "U0000000,EUR,STK,WRLD,XX0000000017,4471182299,20260902;101503,"
    "abc,711.72,BUY,-1.25,EUR"
)
BROKEN_TRADES = _LINES[0] + "\n" + UNREADABLE_TRADE + "\n" + CASH_ONLY

#: A fill identical (asset, date, quantity, price) to a row ``migrate_legacy``
#: would have written for the "etf" table, under a fresh IBKR TradeID.
DUP_TRADE = (
    "U0000000,EUR,STK,WRLD,XX0000000017,9000001,20260902;101503,3,711.72,BUY,-1.25,EUR"
)
#: A genuinely new fill, dated after any migrated history.
NEW_TRADE = (
    "U0000000,EUR,STK,WRLD,XX0000000017,9000002,20260910;101503,1,720.00,BUY,-1.25,EUR"
)
DUP_TRADE_ONLY = _LINES[0] + "\n" + DUP_TRADE + "\n"
NEW_TRADE_ONLY = _LINES[0] + "\n" + NEW_TRADE + "\n"
DUP_AND_NEW_TRADES = _LINES[0] + "\n" + DUP_TRADE + "\n" + NEW_TRADE + "\n"


def _without_column(section: str, column: str) -> str:
    """``section`` with ``column`` and its cells cut out of every row."""
    rows = [row.split(",") for row in section.splitlines()]
    at = rows[0].index(column)
    return (
        "\n".join(
            ",".join(cell for index, cell in enumerate(row) if index != at)
            for row in rows
        )
        + "\n"
    )


#: The saved query as it is before the user edits it: no ``TradeID`` column.
NO_TRADE_ID = _without_column(TRADES_ONLY, "TradeID") + CASH_ONLY
#: The cash section with no ``TransactionID``: the same gap, the dividend half.
NO_TRANSACTION_ID = TRADES_ONLY + _without_column(CASH_ONLY, "TransactionID")
#: Neither section carries its own id.
NO_IDS = _without_column(TRADES_ONLY, "TradeID") + _without_column(
    CASH_ONLY, "TransactionID"
)

IB = IbConfig(
    token="TKN", query_id="Q1", symbol_map={"WRLC": "WRLD.DE", "WRLD": "WRLD.DE"}
)


def statement_fn(body: str) -> Any:
    calls: list[dict[str, Any]] = []

    async def fn(fetch: Any, session: Any, **kwargs: Any) -> str:
        calls.append(kwargs)
        return body

    fn.calls = calls  # type: ignore[attr-defined]
    return fn


def test_importer_declares_both_cursor_classes() -> None:
    importer = IbkrImporter(config=IB)

    assert importer.name == "ibkr"
    assert importer.asset_class is AssetClass.ETF
    assert set(importer.cursor_classes) == {AssetClass.ETF, AssetClass.STOCK}
    assert importer.sources == ("ibkr", LEGACY_SOURCE), (
        "the migrated fills are this importer's own history; without them the "
        "cursor on a freshly migrated database falls back to 365 days of "
        "full re-import"
    )


def test_the_declared_asset_class_is_the_one_the_records_get(core_db: Path) -> None:
    # An asset's identity is (class, identifier), so a label that disagreed
    # with what the parsers write would register a second asset for the same
    # holding the day anything started trusting it.
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert {r.asset.asset_class for r in records} == {importer.asset_class}


def test_a_different_asset_class_governs_both_sections(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn, asset_class=AssetClass.STOCK)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert {r.asset.asset_class for r in records} == {AssetClass.STOCK}


def test_the_importer_satisfies_the_broker_importer_protocol() -> None:
    # Annotated, so mypy checks the conformance and not only ``isinstance``.
    importer: BrokerImporter = IbkrImporter(config=IB)

    assert isinstance(importer, BrokerImporter)


def test_fetch_parses_trades_and_cash_transactions_from_one_statement(
    core_db: Path,
) -> None:
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    types = [r.type for r in records]
    assert TxType.BUY in types and TxType.SELL in types
    assert TxType.DIVIDEND in types and TxType.FEE in types
    assert not any(
        r.asset.identifier.startswith("EUR.CZK") for r in records
    ), "FX rows excluded"


def test_fetch_applies_the_symbol_map_and_keeps_the_trade_id(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)

    records = asyncio.run(
        IbkrImporter(config=IB, statement_fn=fn).fetch(FakeCtx(db_path=core_db), None)
    )

    sell = next(r for r in records if r.type is TxType.SELL)
    assert sell.asset.identifier == "WRLD.DE", "WRLC is mapped onto the listed symbol"
    assert sell.external_id == "trade:4471182202"
    assert sell.quantity == -2 and sell.amount > 0, "a SELL is a positive cash effect"


def test_the_symbol_map_reaches_the_dividend_too(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)

    records = asyncio.run(
        IbkrImporter(config=IB, statement_fn=fn).fetch(FakeCtx(db_path=core_db), None)
    )

    dividend = next(r for r in records if r.type is TxType.DIVIDEND)
    assert dividend.asset.identifier == "WRLD.DE", "the payout lands on the holding"
    assert dividend.external_id == "cash:9912345601"


def test_fetch_drops_records_before_since(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), "2026-09-04"))

    assert {r.date for r in records} == {"2026-09-04", "2026-09-05"}


def test_fetch_passes_the_credentials_but_no_date_range_by_default(
    core_db: Path,
) -> None:
    fn = statement_fn(STATEMENT)

    asyncio.run(
        IbkrImporter(config=IB, statement_fn=fn).fetch(
            FakeCtx(db_path=core_db), "2025-09-11"
        )
    )

    assert fn.calls[0]["token"] == "TKN"
    assert fn.calls[0]["query_id"] == "Q1"
    assert fn.calls[0]["date_range"] is None


def test_date_range_is_sent_when_explicitly_enabled(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn, date_range=True)

    asyncio.run(
        importer.fetch(FakeCtx(today="2026-09-10", db_path=core_db), "2025-09-11")
    )

    assert fn.calls[0]["date_range"] == ("2025-09-11", "2026-09-10")


def test_a_statement_without_the_trades_section_is_fatal(core_db: Path) -> None:
    # A silent empty import would read as "no activity" and stop tracking a
    # live account, so a Flex query missing the section has to fail the job.
    fn = statement_fn(CASH_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    with pytest.raises(FlexError, match="Trades"):
        asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))


def test_the_fatal_error_never_quotes_the_credentials(core_db: Path) -> None:
    fn = statement_fn(CASH_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert "TKN" not in str(excinfo.value) and "Q1" not in str(excinfo.value)


def test_a_present_but_empty_trades_section_is_recorded_not_hidden(
    core_db: Path,
) -> None:
    fn = statement_fn(EMPTY_TRADES)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert [r.type for r in records] == [TxType.DIVIDEND, TxType.FEE]
    assert importer.details["no_records"] == ["trades"]


def test_a_missing_cash_section_is_recorded_but_not_fatal(core_db: Path) -> None:
    # The Cash Transactions section is a documented user action still pending,
    # so its absence is reported rather than raised.
    fn = statement_fn(TRADES_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert len(records) == 2, "both real trades; the FX row is not one"
    assert importer.details["missing_sections"] == ["cash_transactions"]
    assert "no_records" not in importer.details


def test_a_trades_section_without_tradeid_is_reported_not_fatal(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Without TradeID the parser falls back to a fingerprint of the values, and
    # two partial fills of one order on one day share it -- one row is then
    # dropped as a duplicate and half a position disappears. It stays a bridge
    # rather than a failure, so the run says so instead of importing nothing.
    fn = statement_fn(NO_TRADE_ID)
    importer = IbkrImporter(config=IB, statement_fn=fn)
    log = logging.getLogger("yap.test.ibkr")

    with caplog.at_level(logging.WARNING, logger=log.name):
        records = asyncio.run(importer.fetch(FakeCtx(log=log, db_path=core_db), None))

    assert len(records) == 4, "the statement still imports"
    assert not any(r.external_id.startswith("trade:") for r in records)
    assert importer.details["missing_columns"] == ["TradeID"]


def test_the_tradeid_warning_names_what_to_fix(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fn = statement_fn(NO_TRADE_ID)
    log = logging.getLogger("yap.test.ibkr")

    with caplog.at_level(logging.WARNING, logger=log.name):
        asyncio.run(
            IbkrImporter(config=IB, statement_fn=fn).fetch(
                FakeCtx(log=log, db_path=core_db), None
            )
        )

    assert "TradeID" in caplog.text and "Flex query" in caplog.text


def test_a_cash_section_without_transactionid_is_reported_too(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The same defect in the dividends half: two identical withholding-tax
    # lines on one day fingerprint alike, and one of them is dropped.
    fn = statement_fn(NO_TRANSACTION_ID)
    importer = IbkrImporter(config=IB, statement_fn=fn)
    log = logging.getLogger("yap.test.ibkr")

    with caplog.at_level(logging.WARNING, logger=log.name):
        records = asyncio.run(importer.fetch(FakeCtx(log=log, db_path=core_db), None))

    assert len(records) == 4, "the statement still imports"
    assert not any(r.external_id.startswith("cash:") for r in records)
    assert importer.details["missing_columns"] == ["TransactionID"]
    assert "TransactionID" in caplog.text and "Flex query" in caplog.text


def test_both_id_columns_are_reported_together(core_db: Path) -> None:
    fn = statement_fn(NO_IDS)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert importer.details["missing_columns"] == ["TradeID", "TransactionID"]


def test_a_section_the_query_does_not_carry_is_not_a_missing_column(
    core_db: Path,
) -> None:
    # The cash section is absent altogether; that is ``missing_sections``, and
    # naming its columns as well would be the same gap reported twice.
    fn = statement_fn(TRADES_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert "missing_columns" not in importer.details


def test_a_statement_with_tradeid_reports_no_missing_columns(core_db: Path) -> None:
    fn = statement_fn(STATEMENT)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert "missing_columns" not in importer.details


def test_skipped_rows_are_surfaced_for_the_broker_job_to_report(
    core_db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fn = statement_fn(BROKEN_TRADES)
    importer = IbkrImporter(config=IB, statement_fn=fn)
    log = logging.getLogger("yap.test.ibkr")

    with caplog.at_level(logging.WARNING, logger=log.name):
        records = asyncio.run(importer.fetch(FakeCtx(log=log, db_path=core_db), None))

    assert [r.type for r in records] == [TxType.DIVIDEND, TxType.FEE]
    assert importer.details["skipped_rows"] == [
        "trades[0]: WRLD: unparsable amount: 'abc'"
    ]
    assert "WRLD" in caplog.text


def test_details_describe_the_last_fetch_only(core_db: Path) -> None:
    importer = IbkrImporter(config=IB, statement_fn=statement_fn(TRADES_ONLY))
    asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    importer.statement_fn = statement_fn(STATEMENT)
    asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert importer.details == {}, "the previous run's gaps do not linger"


# --- the migration overlap --------------------------------------------------
#
# ``migrate_legacy`` carried the old ``etf``/``stocks`` tables over as
# ``source = "legacy"``; this importer writes ``source = "ibkr"`` with a fresh
# ``TradeID``. Every test below seeds the migrated row exactly as
# ``migrate_legacy._holdings`` would have.


def test_a_fill_the_legacy_migration_already_holds_is_not_imported_again(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(
        asset_class=AssetClass.ETF, identifier="WRLD.DE", currency="EUR"
    )
    seed.tx(
        asset_id=asset_id,
        date="2026-09-02",
        type=TxType.BUY,
        amount=3 * 711.72,
        quantity=3.0,
        price=711.72,
        currency="EUR",
        source=LEGACY_SOURCE,
        external_id="legacy:etf:1",
    )
    conn.commit()
    fn = statement_fn(DUP_TRADE_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert records == [], (
        "the fill is already in the ledger under a legacy id, and "
        "(source, external_id) would never have caught it"
    )
    assert importer.details[ALREADY_IN_LEDGER] == 1


def test_a_genuinely_new_fill_survives_alongside_a_duplicate(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(
        asset_class=AssetClass.ETF, identifier="WRLD.DE", currency="EUR"
    )
    seed.tx(
        asset_id=asset_id,
        date="2026-09-02",
        type=TxType.BUY,
        amount=3 * 711.72,
        quantity=3.0,
        price=711.72,
        currency="EUR",
        source=LEGACY_SOURCE,
        external_id="legacy:etf:1",
    )
    conn.commit()
    fn = statement_fn(DUP_AND_NEW_TRADES)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert [r.external_id for r in records] == [
        "trade:9000002"
    ], "only the duplicate is dropped; the genuinely new fill still imports"
    assert importer.details[ALREADY_IN_LEDGER] == 1


def test_a_ledger_with_no_migrated_history_suppresses_nothing(core_db: Path) -> None:
    fn = statement_fn(DUP_TRADE_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert len(records) == 1
    assert ALREADY_IN_LEDGER not in importer.details


def test_a_fill_past_the_watermark_is_left_to_the_external_id_dedupe(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    # An old migration plus a row this importer wrote itself on a later run.
    # The second must not be suppressed by value: past the watermark the
    # ledger's own (source, external_id) rule is the right and only one.
    asset_id = seed.asset(
        asset_class=AssetClass.ETF, identifier="WRLD.DE", currency="EUR"
    )
    seed.tx(
        asset_id=asset_id,
        date="2025-01-01",
        type=TxType.BUY,
        amount=100.0,
        quantity=1.0,
        price=100.0,
        currency="EUR",
        source=LEGACY_SOURCE,
        external_id="legacy:etf:0",
    )
    seed.tx(
        asset_id=asset_id,
        date="2026-09-02",
        type=TxType.BUY,
        amount=3 * 711.72,
        quantity=3.0,
        price=711.72,
        currency="EUR",
        source="ibkr",
        external_id="trade:9000001",
    )
    conn.commit()
    fn = statement_fn(DUP_TRADE_ONLY)
    importer = IbkrImporter(config=IB, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert "trade:9000001" in {r.external_id for r in records}
    assert ALREADY_IN_LEDGER not in importer.details


# --- asset identity ----------------------------------------------------------


def test_a_symbol_under_its_migrated_alias_attaches_to_the_existing_asset(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder
) -> None:
    # The bug, reproduced: a legacy holding stored as "WRLD.DE" (the ticker the
    # old Broker X statement used), and a live IBKR statement naming the very same
    # ETF by its own ticker ("WRLD"), with no per-deployment symbol_map at all
    # -- the [aliases] entry alone is what collapses them.
    existing_id = seed.asset(
        asset_class=AssetClass.ETF, identifier="WRLD.DE", currency="EUR"
    )
    conn.commit()
    bare_config = IbConfig(token="TKN", query_id="Q1", symbol_map={"WRLD": "WRLD.DE"})
    fn = statement_fn(NEW_TRADE_ONLY)
    importer = IbkrImporter(config=bare_config, statement_fn=fn)

    records = asyncio.run(importer.fetch(FakeCtx(db_path=core_db), None))

    assert [r.asset.identifier for r in records] == ["WRLD.DE"]
    written = ledger.upsert_records(conn, records, source="ibkr")
    assert written.inserted == 1

    matching = [
        asset
        for asset in assets_repo.list_assets(conn, AssetClass.ETF)
        if asset.identifier == "WRLD.DE"
    ]
    assert len(matching) == 1, "WRLC/WRLD must not fork a second asset"
    assert matching[0].id == existing_id


def test_build_requires_credentials(config: Config) -> None:
    # The section is always present; "not configured" is a None credential.
    without_ib = replace(config, sections={})

    with pytest.raises(ConfigError, match=r"\[ib\]"):
        build(FakeCtx(config=without_ib))


def test_build_reports_a_missing_config_section_without_crashing() -> None:
    with pytest.raises(ConfigError, match=r"\[ib\]"):
        build(FakeCtx(config=None))


def test_build_returns_an_importer_when_the_section_is_filled(config: Config) -> None:
    importer = build(FakeCtx(config=config))

    assert importer.config.token == "test-token"
    assert importer.config.query_id == "1234567"
    assert importer.config.symbol_map == {"WRLC": "WRLD.DE", "WRLD": "WRLD.DE"}
