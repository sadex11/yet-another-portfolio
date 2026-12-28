from __future__ import annotations

import stat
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


def test_the_command_prints_the_token_once(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["mcp", "token"]) == cli.EXIT_OK
    token = capsys.readouterr().out.split()[-1]
    assert mcp_token.verify(token)

    assert cli.main(["mcp", "status"]) == cli.EXIT_OK
    assert token not in capsys.readouterr().out
    assert cli.main(["mcp", "token", "--remove"]) == cli.EXIT_OK
    assert mcp_token.stored_digest() is None
