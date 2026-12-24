"""Fixtures for the ``yap.core`` test suite.

Every test here runs against a throwaway database (``YAP_DB`` points
into ``tmp_path``) and with the network shut off.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from yap.core.config import CONFIG_ENV_VAR
from yap.core.db.connection import DB_ENV_VAR, connect
from yap.core.db.schema import ensure_schema
from yap.core.models import (
    AssetClass,
    PriceSource,
    TxType,
    normalize_amount,
    normalize_quantity,
)

#: Every date-dependent assertion in the core suite is anchored here.
TODAY = date(2026, 9, 10)
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

SAMPLE_CONFIG_TOML = """\
[db]
path = "/tmp/yap-sample.db"

[sync]
display_currencies = ["CZK", "EUR", "USD"]
price_history_floor = 2015-01-01
job_timeout_seconds = 120
log_dir = "/tmp/yap-logs"

[aliases]
WRLD = "WRLD.DE"

[ib]
token = "test-token"
query_id = "1234567"
symbol_map = { WRLC = "WRLD.DE", WRLD = "WRLD.DE" }

[coinmate]
client_id = "42"
public_key = "public"
private_key = "private"
pairs = ["BTC_CZK", "ETH_CZK"]

[fund_house]
user = "fund_house-user"
password = "fund_house-password"

[bond_shop]
user = "bond_shop-user"
password = "bond_shop-password"

[broker_x]
symbol_map = { "ABCD.FR" = "ABCD", "EFGH.UK" = "IJKL" }
"""


@pytest.fixture
def today() -> date:
    """The frozen "now" of the core suite."""
    return TODAY


@pytest.fixture
def core_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``YAP_DB`` at a fresh, schema-created temporary database."""
    path = tmp_path / "yap.db"
    monkeypatch.setenv(DB_ENV_VAR, str(path))
    conn = connect()
    try:
        ensure_schema(conn)
    finally:
        conn.close()
    return path


@pytest.fixture
def conn(core_db: Path) -> Iterator[sqlite3.Connection]:
    """An open connection to the temporary database."""
    connection = connect()
    try:
        yield connection
    finally:
        connection.close()


class Seeder:
    """Write rows straight into the schema, bypassing the repositories.

    Tests for the repositories must not use the repositories to set up their
    own preconditions, so this helper speaks SQL. It applies the sign
    convention for you: pass magnitudes.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection
        self._sequence = 0

    def asset(
        self,
        *,
        asset_class: AssetClass = AssetClass.ETF,
        identifier: str = "AAA",
        currency: str = "EUR",
        isin: str | None = None,
        name: str | None = None,
        price_source: PriceSource = PriceSource.NONE,
        source_ref: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Insert an asset, or return the id of an identical existing one.

        Re-seeding the same asset is a no-op, but a second call that changes any
        other column raises: silently keeping the first definition would make a
        test assert against a row it did not ask for.
        """
        wanted = {
            "isin": isin,
            "name": name,
            "currency": currency,
            "price_source": str(price_source),
            "source_ref": source_ref,
            "extra": extra or {},
        }
        existing = self.conn.execute(
            "SELECT id, isin, name, currency, price_source, source_ref, extra "
            "FROM assets WHERE asset_class = ? AND identifier = ?",
            (str(asset_class), identifier),
        ).fetchone()
        if existing is not None:
            stored = {key: existing[key] for key in wanted}
            stored["extra"] = json.loads(str(stored["extra"]))
            differing = sorted(key for key in wanted if stored[key] != wanted[key])
            if differing:
                raise ValueError(
                    f"asset {str(asset_class)}/{identifier} already seeded with a "
                    f"different {', '.join(differing)}"
                )
            return int(existing["id"])

        cursor = self.conn.execute(
            "INSERT INTO assets (asset_class, identifier, isin, name, "
            "currency, price_source, source_ref, extra) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(asset_class),
                identifier,
                isin,
                name,
                currency,
                str(price_source),
                source_ref,
                json.dumps(extra or {}),
            ),
        )
        return int(cursor.lastrowid or 0)

    def tx(
        self,
        *,
        asset_id: int,
        date: str,
        type: TxType,
        amount: float,
        currency: str = "EUR",
        quantity: float | None = None,
        price: float | None = None,
        source: str = "test",
        external_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Insert one transaction, normalising ``amount`` and ``quantity``.

        Both follow the sign convention, so callers pass magnitudes: a ``SELL``
        stores a negative quantity, a ``BUY`` a positive one, and every other
        type keeps the quantity it was given (``None`` stays ``NULL``).
        """
        self._sequence += 1
        cursor = self.conn.execute(
            "INSERT INTO transactions (asset_id, date, type, quantity, price, "
            "amount, currency, source, external_id, extra) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                asset_id,
                date,
                str(type),
                normalize_quantity(type, quantity),
                price,
                normalize_amount(type, amount),
                currency,
                source,
                external_id or f"seed:{self._sequence}",
                json.dumps(extra or {}),
            ),
        )
        return int(cursor.lastrowid or 0)

    def price(
        self,
        *,
        asset_id: int,
        date: str,
        close: float,
        currency: str = "EUR",
        source: str = "test",
    ) -> None:
        """Insert or replace one daily close."""
        self.conn.execute(
            "INSERT INTO prices (asset_id, date, close, currency, source) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (asset_id, date) DO UPDATE SET close = excluded.close",
            (asset_id, date, close, currency, source),
        )

    def fx(self, date: str, quote: str, rate: float, source: str = "test") -> None:
        """Insert or replace one EUR-based daily rate."""
        self.conn.execute(
            "INSERT INTO fx_rates (date, base, quote, rate, source) "
            "VALUES (?, 'EUR', ?, ?, ?) "
            "ON CONFLICT (date, base, quote) DO UPDATE SET rate = excluded.rate",
            (date, quote, rate, source),
        )


@pytest.fixture
def seed(conn: sqlite3.Connection) -> Seeder:
    """A :class:`Seeder` bound to the temporary database."""
    return Seeder(conn)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly instead of touching the network.

    Sockets are blocked outright, which covers every client library; the named
    entry points of the libraries this project uses are patched too so the
    failure message points at the call site.
    """

    def deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr("socket.socket.connect", deny)
    monkeypatch.setattr("socket.create_connection", deny)
    monkeypatch.setattr("requests.Session.request", deny)
    if "aiohttp" in sys.modules:
        monkeypatch.setattr("aiohttp.ClientSession._request", deny)
    if "yfinance" in sys.modules:
        monkeypatch.setattr("yfinance.Ticker.history", deny)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the config loader at paths that do not exist.

    Without this a bare ``load_config()`` would read the developer's real
    ``~/.config/yap/config.toml``. Tests that want a file opt in (``sample_config``, or
    their own ``monkeypatch``), which overrides what is set here.
    """
    monkeypatch.setenv(CONFIG_ENV_VAR, str(tmp_path / "no-such-config.toml"))


@pytest.fixture
def sample_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_config: None
) -> Path:
    """Write a complete config file and point ``YAP_CONFIG`` at it."""
    path = tmp_path / "config.toml"
    path.write_text(SAMPLE_CONFIG_TOML, encoding="utf-8")
    path.chmod(0o600)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(path))
    return path


@pytest.fixture
def lender_a_xlsx() -> Path:
    """The anonymised 94-row Lender A export used as the P2P golden fixture."""
    return FIXTURES / "lender_a_transactions.xlsx"
