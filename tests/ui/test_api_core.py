from __future__ import annotations

import inspect
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from yap.core import read_api as core_read_api
from yap.ui import api as ui_api
from yap.ui.api_core import CoreApi


def test_core_api_satisfies_the_protocol() -> None:
    assert isinstance(CoreApi(), ui_api.ReadApi)


def test_default_api_returns_a_core_api() -> None:
    assert isinstance(ui_api.default_api(), CoreApi)


#: What CoreApi actually passes to each core function, keyword by keyword.
#: If core's signature moves, exactly one of these rows fails and names it.
PASSED_KEYWORDS: dict[str, set[str]] = {
    "positions": {"as_of", "display_ccy", "asset_class"},
    "value_series": {
        "display_ccy",
        "asset_class",
        "asset_id",
        "from_",
        "to",
        "by",
    },
    "income_series": {"display_ccy", "asset_class", "freq"},
    "price_series": {"asset_id", "display_ccy", "from_", "to"},
    "transactions": {"asset_class", "asset_id"},
    "assets": {"asset_class"},
    "add_trade": {
        "asset_class",
        "identifier",
        "date",
        "tx_type",
        "amount",
        "currency",
        "quantity",
        "price",
        "name",
        "isin",
        "price_source",
        "source_ref",
        "extra",
        "asset_extra",
    },
    "add_income": {
        "asset_class",
        "identifier",
        "date",
        "tx_type",
        "amount",
        "currency",
        "name",
        "isin",
        "price_source",
        "source_ref",
        "extra",
        "asset_extra",
    },
    "add_value_snapshot": {
        "asset_class",
        "identifier",
        "date",
        "value",
        "currency",
        "name",
        "source_ref",
        "extra",
    },
    "add_p2p_transaction": {
        "platform",
        "date",
        "raw_type",
        "amount",
        "currency",
        "loan_id",
        "country",
        "loan_status",
    },
}


@pytest.mark.parametrize("name", sorted(PASSED_KEYWORDS))
def test_core_accepts_every_keyword_the_adapter_passes(name: str) -> None:
    core_params = set(inspect.signature(getattr(core_read_api, name)).parameters)
    missing = PASSED_KEYWORDS[name] - core_params
    assert missing == set(), f"{name}: core has no {sorted(missing)}"


def test_add_asset_is_positional_in_core() -> None:
    """CoreApi builds a NewAsset; it does not forward keyword arguments."""
    params = list(inspect.signature(core_read_api.add_asset).parameters)
    assert params == ["conn", "new"]


def test_the_protocol_and_core_agree_on_the_read_frames() -> None:
    from yap.core.metrics.positions import POSITION_COLUMNS

    assert core_read_api.DISPLAY_CURRENCIES == ui_api.DISPLAY_CURRENCIES
    assert POSITION_COLUMNS[-2:] == ("pnl_pct", "weight")
    assert core_read_api.PRICE_SERIES_COLUMNS == (
        "date",
        "price",
        "buy_quantity",
        "buy_price",
        "sell_quantity",
        "sell_price",
    )


def test_every_call_opens_and_closes_one_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[sqlite3.Connection] = []
    closed: list[sqlite3.Connection] = []

    class Tracked(sqlite3.Connection):
        def close(self) -> None:
            closed.append(self)
            super().close()

    def fake_connect(path: Any = None) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", factory=Tracked)
        opened.append(conn)
        return conn

    import yap.ui.api_core as module

    monkeypatch.setattr(module, "connect", fake_connect)
    monkeypatch.setattr(
        module.read_api, "positions", lambda conn, **kwargs: pd.DataFrame()
    )

    CoreApi().positions(as_of=date(2026, 9, 10), display_ccy="CZK")

    assert len(opened) == 1
    assert closed == opened


def test_a_failing_read_still_closes_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yap.ui.api_core as module

    closed: list[bool] = []

    class Boom(sqlite3.Connection):
        def close(self) -> None:
            closed.append(True)
            super().close()

    monkeypatch.setattr(
        module, "connect", lambda path=None: sqlite3.connect(":memory:", factory=Boom)
    )

    def explode(conn: Any, **kwargs: Any) -> pd.DataFrame:
        raise RuntimeError("boom")

    monkeypatch.setattr(module.read_api, "positions", explode)

    with pytest.raises(RuntimeError):
        CoreApi().positions(as_of=date(2026, 9, 10), display_ccy="CZK")
    assert closed == [True]


def test_reads_the_database_the_config_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing

    from yap.ui import api_core

    database = tmp_path / "named.db"
    config = tmp_path / "config.toml"
    config.write_text(f'[db]\npath = "{database}"\n')
    config.chmod(0o600)
    monkeypatch.setenv("YAP_CONFIG", str(config))
    monkeypatch.delenv("YAP_DB", raising=False)

    with closing(api_core._open()) as conn:
        opened = conn.execute("PRAGMA database_list").fetchone()["file"]

    assert Path(opened) == database
