from __future__ import annotations

import json
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from yap.core import cli, mcp_token


@pytest.fixture(autouse=True)
def own_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))


def test_only_the_digest_is_stored_and_only_for_the_owner() -> None:
    token = mcp_token.create()
    path = mcp_token.token_path()

    assert token not in path.read_text()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(path.parent.iterdir()) == [path]
    assert mcp_token.verify(token)
    assert not mcp_token.verify(token + "x")


def test_a_new_token_replaces_the_old_and_removing_it_verifies_nothing() -> None:
    old = mcp_token.create()
    new = mcp_token.create()

    assert not mcp_token.verify(old)
    assert mcp_token.remove()
    assert not mcp_token.verify(new)
    assert not mcp_token.remove()


def test_a_damaged_file_is_an_error_not_an_absent_token() -> None:
    mcp_token.token_path().write_text("not a digest\n")

    with pytest.raises(mcp_token.TokenError):
        mcp_token.verify("anything")


@pytest.mark.parametrize(
    "record",
    [
        {"sha256": "0" * 64},
        {"sha256": "0" * 64, "created": "2026-01-01", "expires": "2026-02-01"},
        {
            "sha256": "0" * 64,
            "created": "2026-02-01T00:00:00+00:00",
            "expires": "2026-01-01T00:00:00+00:00",
        },
        {"sha256": "0" * 64, "created": "soon", "expires": "later"},
        [],
    ],
)
def test_missing_or_impossible_dates_are_damage(record: object) -> None:
    mcp_token.token_path().write_text(json.dumps(record))

    with pytest.raises(mcp_token.TokenError):
        mcp_token.stored()


def test_a_token_is_valid_only_between_its_dates() -> None:
    made = datetime(2026, 1, 1, 12, tzinfo=UTC)
    token = mcp_token.create(days=30, now=made)

    assert mcp_token.verify(token, made)
    assert mcp_token.verify(token, made - timedelta(hours=1))
    assert mcp_token.verify(token, made + timedelta(days=30, seconds=-1))
    assert not mcp_token.verify(token, made + timedelta(days=30))
    assert not mcp_token.verify(token, made - timedelta(days=2))


@pytest.mark.parametrize("days", [0, -1, 366])
def test_a_period_out_of_range_is_refused(days: int) -> None:
    with pytest.raises(mcp_token.TokenError):
        mcp_token.create(days=days)

    assert mcp_token.stored() is None


def test_status_says_when_the_token_has_expired(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mcp_token.create(days=1, now=datetime(2020, 1, 1, tzinfo=UTC))

    assert cli.main(["mcp", "status"]) == cli.EXIT_OK
    assert "expired" in capsys.readouterr().out


def test_the_command_prints_the_token_once(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["mcp", "token"]) == cli.EXIT_OK
    token = capsys.readouterr().out.split()[-1]
    assert mcp_token.verify(token)

    assert cli.main(["mcp", "status"]) == cli.EXIT_OK
    assert token not in capsys.readouterr().out
    assert cli.main(["mcp", "token", "--remove"]) == cli.EXIT_OK
    assert mcp_token.stored() is None


def test_a_token_of_an_older_version_says_so() -> None:
    mcp_token.token_path().write_text("0" * 64 + "\n")

    with pytest.raises(mcp_token.TokenError, match="older version"):
        mcp_token.stored()
