"""The core fixtures themselves: isolation, seeding and the network guard."""

import os
import socket
import sqlite3
import tomllib
from datetime import date
from pathlib import Path

import pytest
import requests

from yap.core import config
from yap.core.db.connection import DB_ENV_VAR, DEFAULT_DB_PATH, db_path
from yap.core.models import AssetClass, PriceSource, TxType

from tests.core.conftest import Seeder


def test_core_db_points_the_env_var_at_a_temporary_file(core_db: Path) -> None:
    assert core_db.exists()
    assert db_path() == core_db
    assert core_db != DEFAULT_DB_PATH
    assert DB_ENV_VAR == "YAP_DB"


def test_conn_sees_the_created_schema(conn: sqlite3.Connection) -> None:
    names = {
        str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master").fetchall()
    }

    assert {"assets", "transactions", "prices", "fx_rates", "sync_runs"} <= names


def test_today_is_the_frozen_reference_date(today: date) -> None:
    assert today == date(2026, 9, 10)


def test_seeder_writes_rows_that_satisfy_the_check_constraints(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
        extra={"kind": "core"},
    )
    seed.tx(
        asset_id=asset_id,
        date="2026-01-02",
        type=TxType.BUY,
        amount=520.0,
        quantity=1.0,
        price=520.0,
    )
    seed.price(asset_id=asset_id, date="2026-09-10", close=545.0)
    seed.fx("2026-09-10", "CZK", 25.1)

    stored = conn.execute("SELECT type, amount, quantity FROM transactions").fetchone()
    assert stored["type"] == "BUY"
    # The seeder normalises the sign, so callers may pass a magnitude.
    assert stored["amount"] == pytest.approx(-520.0)
    assert conn.execute("SELECT close FROM prices").fetchone()[0] == 545.0
    assert conn.execute("SELECT rate FROM fx_rates").fetchone()[0] == 25.1
    assert (
        conn.execute("SELECT json_extract(extra, '$.kind') FROM assets").fetchone()[0]
        == "core"
    )


def test_seeder_normalises_the_quantity_sign_for_a_sale(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(identifier="WRLD.DE")

    seed.tx(
        asset_id=asset_id,
        date="2026-02-03",
        type=TxType.SELL,
        amount=100.0,
        quantity=2.0,
    )

    stored = conn.execute("SELECT amount, quantity FROM transactions").fetchone()
    assert stored["amount"] == pytest.approx(100.0)
    # The SELL quantity CHECK requires quantity <= 0; the seeder applies the sign.
    assert stored["quantity"] == pytest.approx(-2.0)


def test_seeder_leaves_quantity_alone_when_the_type_has_no_convention(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(identifier="AAA")

    seed.tx(asset_id=asset_id, date="2026-02-03", type=TxType.DEPOSIT, amount=1.0)
    seed.tx(
        asset_id=asset_id,
        date="2026-02-04",
        type=TxType.ADJUSTMENT,
        amount=-1.0,
        quantity=-3.0,
    )

    quantities = [
        row[0] for row in conn.execute("SELECT quantity FROM transactions ORDER BY id")
    ]
    assert quantities == [None, -3.0]


def test_seeder_reuses_an_existing_asset_and_makes_unique_external_ids(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    first = seed.asset(identifier="AAA", extra={"kind": "core"})
    again = seed.asset(identifier="AAA", extra={"kind": "core"})

    assert first == again
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1

    seed.tx(asset_id=first, date="2026-01-02", type=TxType.DEPOSIT, amount=1.0)
    seed.tx(asset_id=first, date="2026-01-02", type=TxType.DEPOSIT, amount=1.0)

    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 2


def test_seeder_rejects_a_conflicting_redefinition_of_an_asset(seed: Seeder) -> None:
    seed.asset(identifier="AAA", currency="EUR", name="Acme")

    with pytest.raises(ValueError, match="currency"):
        seed.asset(identifier="AAA", currency="CZK", name="Acme")


def test_no_network_blocks_sockets_and_requests() -> None:
    with pytest.raises(AssertionError, match="must not use the network"):
        socket.create_connection(("example.com", 80))
    with (
        socket.socket() as sock,
        pytest.raises(AssertionError, match="must not use the network"),
    ):
        sock.connect(("example.com", 80))
    with pytest.raises(AssertionError, match="must not use the network"):
        requests.get("https://example.com", timeout=1)


def test_sample_config_is_readable_toml_behind_the_env_var(
    sample_config: Path,
) -> None:
    assert os.environ["YAP_CONFIG"] == str(sample_config)

    data = tomllib.loads(sample_config.read_text(encoding="utf-8"))
    assert data["sync"]["display_currencies"] == ["CZK", "EUR", "USD"]
    assert data["ib"]["token"] == "test-token"


def test_a_bare_load_config_cannot_reach_the_developers_own_files(
    tmp_path: Path,
) -> None:
    """The autouse ``isolated_config`` fixture keeps real files out of reach."""
    assert Path(os.environ["YAP_CONFIG"]).parent == tmp_path
    assert not Path(os.environ["YAP_CONFIG"]).exists()

    assert config.load_config() == config.Config(path=None)
