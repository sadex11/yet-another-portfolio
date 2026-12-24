"""The config file: the core's own tables, and the rest handed to connectors."""

from datetime import date
from pathlib import Path

import pytest

from yap.core.config import (
    Config,
    ConfigError,
    config_path,
    load_config,
    login_config,
    scrub_secrets,
)

FULL = """
[db]
path = "~/data/yap.db"

[sync]
display_currencies = ["EUR"]
price_history_floor = 2015-01-01
job_timeout_seconds = 5
log_dir = "/tmp/yap-logs"

[aliases]
"ABC.FR" = "ABC"
"XYZ" = "XYZ.DE"

[ib]
token = "CANARYTOKEN"
symbol_map = { XYZ = "XYZ.AS" }

[fund_house]
user = "u"
password = "CANARYPASSWORD"
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    path.chmod(0o600)
    return path


def test_the_core_tables_are_read(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, FULL))

    assert config.db_path == Path("~/data/yap.db").expanduser()
    assert config.sync.display_currencies == ("EUR",)
    assert config.sync.price_history_floor == date(2015, 1, 1).isoformat()
    assert config.sync.job_timeout_seconds == 5.0
    assert config.sync.log_dir == Path("/tmp/yap-logs")


def test_connector_tables_are_handed_over_untouched(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, FULL))

    assert config.section("ib")["token"] == "CANARYTOKEN"
    assert config.section("absent") == {}
    assert login_config(config.section("fund_house")).user == "u"


def test_a_connectors_symbol_map_outranks_the_aliases(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, FULL))

    assert config.symbol_map("ib") == {"ABC.FR": "ABC", "XYZ": "XYZ.AS"}
    assert config.symbol_map("other") == {"ABC.FR": "ABC", "XYZ": "XYZ.DE"}


def test_a_missing_file_means_defaults(tmp_path: Path) -> None:
    config = load_config(tmp_path / "none.toml")

    assert config.path is None
    assert config.sections == {}
    assert config.sync == Config(path=None).sync


def test_the_environment_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "mine.toml"))

    assert config_path() == tmp_path / "mine.toml"


@pytest.mark.parametrize(
    "text",
    [
        "not = [toml",
        "[sync]\njob_timeout_seconds = 0",
        "[sync]\njob_timeout_seconds = true",
        "[sync]\nprice_history_floor = 'soon'",
        "[sync]\ndisplay_currencies = 'EUR'",
        "sync = 3",
        "[aliases]\nA = 1",
    ],
)
def test_a_bad_file_is_an_error(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, text))


def test_loose_permissions_are_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write(tmp_path, FULL)
    path.chmod(0o644)

    load_config(path)

    assert "chmod 0600" in caplog.text


def test_no_credential_reaches_a_repr(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, FULL))

    assert "CANARY" not in repr(config)
    assert "CANARY" not in repr(login_config(config.section("fund_house")))


def test_scrubbing_finds_encoded_forms() -> None:
    assert "SECRET" not in scrub_secrets("a=SEC%2FRET b=SEC/RET", ["SEC/RET"])
