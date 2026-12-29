from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from yap.ui import api


def test_display_currencies() -> None:
    assert api.DISPLAY_CURRENCIES == ("CZK", "EUR", "USD")


def test_read_api_methods_take_no_connection() -> None:
    methods = [
        name
        for name, value in vars(api.ReadApi).items()
        if callable(value) and not name.startswith("_")
    ]
    assert set(methods) == {
        "positions",
        "value_series",
        "interval_delta",
        "returns",
        "growth_series",
        "drawdown_series",
        "xirr_trend",
        "income_series",
        "price_series",
        "transactions",
        "assets",
        "last_sync",
        "download_status",
        "confirm_download",
        "sync_version",
        "newest_close",
        "outdated_values",
        "staleness",
        "is_stale",
        "preview_import",
        "import_file",
        "add_trade",
        "add_income",
        "add_value_snapshot",
        "add_asset",
        "add_p2p_transaction",
    }
    for name in methods:
        signature = inspect.signature(getattr(api.ReadApi, name))
        assert "conn" not in signature.parameters, name


def test_write_keywords_use_the_core_names() -> None:
    """These four names drifted once; keep them pinned to core/read_api.py."""

    def params(name: str) -> set[str]:
        return set(inspect.signature(getattr(api.ReadApi, name)).parameters)

    assert {"tx_type", "amount"} <= params("add_trade")
    assert "side" not in params("add_trade") and "fee" not in params("add_trade")
    assert {"asset_class", "identifier", "tx_type"} <= params("add_income")
    assert "asset_id" not in params("add_value_snapshot")
    assert "raw_type" in params("add_p2p_transaction")


def test_default_api_is_callable() -> None:
    assert callable(api.default_api)


def test_display_currencies_come_from_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[sync]\ndisplay_currencies = ["eur", "GBP", "EUR"]\n')
    config.chmod(0o600)
    monkeypatch.setenv("YAP_CONFIG", str(config))

    assert api.display_currencies() == ("EUR", "GBP")
    assert api.entry_currencies() == ("EUR", "GBP", "CZK", "USD")


def test_display_currencies_default_without_a_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "none.toml"))

    assert api.display_currencies() == api.DISPLAY_CURRENCIES
