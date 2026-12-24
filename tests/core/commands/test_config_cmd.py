"""`cli config check` reports section status and never leaks a credential."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pytest

from yap.core import cli
from yap.core.commands import config_cmd
from yap.core.config import CONFIG_ENV_VAR

CANARY = "CANARY_SECRET_VALUE_DO_NOT_LEAK"


def parse(argv: list[str]) -> argparse.Namespace:
    return cli.build_parser().parse_args(argv)


def test_config_check_is_registered_with_its_arguments() -> None:
    assert cli.SUBCOMMANDS["config"].handler is config_cmd.run

    args = parse(["config", "check"])
    assert args.action == "check"
    assert args.path is None
    assert args.verbose is False

    args = parse(["config", "check", "--path", "x.toml", "-v"])
    assert args.path == "x.toml"
    assert args.verbose is True


def test_complete_config_reports_every_section_ready(
    sample_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = config_cmd.run(parse(["config", "check"]))
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "ib: ready" in out
    assert "coinmate: ready" in out
    assert "fund_house: ready" in out
    assert "bond_shop: ready" in out


def test_coinmate_missing_private_key_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "[coinmate]\n" 'client_id = "42"\n' 'public_key = "public"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))

    code = config_cmd.run(parse(["config", "check"]))
    out = capsys.readouterr().out

    assert code == cli.EXIT_CONFIG
    assert "private_key" in out
    assert "coinmate" in out


def test_absent_fund_house_section_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[ib]\ntoken = "t"\nquery_id = "1"\n'
        '[coinmate]\nclient_id = "1"\npublic_key = "p"\nprivate_key = "s"\n'
        '[bond_shop]\nuser = "u"\npassword = "p"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))

    code = config_cmd.run(parse(["config", "check"]))
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "fund_house: not configured" in out


def test_missing_path_names_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "does-not-exist.toml"

    code = config_cmd.run(parse(["config", "check", "--path", str(missing)]))
    captured = capsys.readouterr()

    assert code == cli.EXIT_CONFIG
    assert str(missing) in captured.out + captured.err


def test_malformed_toml_reports_the_parser_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "config.toml"
    bad.write_text("[sync\nbroken = \n", encoding="utf-8")

    code = config_cmd.run(parse(["config", "check", "--path", str(bad)]))
    captured = capsys.readouterr()

    assert code == cli.EXIT_CONFIG
    assert "Cannot read config" in captured.out + captured.err


def test_never_leaks_credential_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "[ib]\n"
        f'token = "{CANARY}"\n'
        f'query_id = "{CANARY}"\n'
        "[coinmate]\n"
        f'client_id = "{CANARY}"\n'
        f'public_key = "{CANARY}"\n'
        f'private_key = "{CANARY}"\n'
        "[fund_house]\n"
        f'user = "{CANARY}"\n'
        f'password = "{CANARY}"\n'
        "[bond_shop]\n"
        f'user = "{CANARY}"\n'
        f'password = "{CANARY}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    caplog.set_level(logging.DEBUG)

    code = config_cmd.run(parse(["config", "check", "-v"]))
    captured = capsys.readouterr()

    assert code == cli.EXIT_OK
    assert CANARY not in captured.out
    assert CANARY not in captured.err
    for record in caplog.records:
        assert CANARY not in record.getMessage()
