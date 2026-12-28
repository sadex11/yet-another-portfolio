from __future__ import annotations

import io
import stat
from pathlib import Path

import pytest

from yap.core import auth, cli

SECRET = "correct horse battery"


@pytest.fixture(autouse=True)
def own_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(auth, "_N", 2**4)


def test_only_a_salted_hash_is_stored_and_only_for_the_owner() -> None:
    path = auth.store(SECRET)
    first = path.read_text()
    auth.store(SECRET)

    assert SECRET not in first
    assert first.startswith("scrypt$")
    assert path.read_text() != first
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(path.parent.iterdir()) == [path]


def test_verify_accepts_the_secret_and_delays_a_wrong_one() -> None:
    auth.store(SECRET)
    waited: list[float] = []

    assert auth.verify(SECRET, sleep=waited.append)
    assert waited == []
    assert not auth.verify(SECRET + "x", sleep=waited.append)
    assert waited == [auth.FAILURE_DELAY_SECONDS]
    assert not auth.verify("", sleep=waited.append)
    assert not auth.verify("x" * (auth.MAX_LENGTH + 1), sleep=waited.append)


def test_nothing_verifies_without_a_login() -> None:
    assert auth.check_usable() is None
    assert not auth.verify(SECRET)


@pytest.mark.parametrize(
    "content",
    ["", "plain text", "md5$1$1$1$YQ==$YQ==", "scrypt$3$8$1$YQ==$YQ==", "scrypt$é"],
)
def test_a_damaged_file_lets_nobody_in(content: str) -> None:
    auth.auth_path().write_text(content, encoding="utf-8")

    with pytest.raises(auth.AuthError):
        auth.verify(SECRET)


def test_a_short_secret_is_refused() -> None:
    with pytest.raises(auth.AuthError):
        auth.store("x" * (auth.MIN_LENGTH - 1))

    assert auth.check_usable() is None


def test_cli_reads_a_piped_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(SECRET + "\n"))

    assert cli.main(["auth", "set"]) == cli.EXIT_OK
    assert auth.verify(SECRET)


def test_cli_generates_a_token_and_removes_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["auth", "set", "--generate"]) == cli.EXIT_OK
    token = capsys.readouterr().out.splitlines()[0].rsplit(" ", 1)[-1]
    assert auth.verify(token)

    assert cli.main(["auth", "remove"]) == cli.EXIT_OK
    assert cli.main(["auth", "status"]) == cli.EXIT_OK
    assert "No login set" in capsys.readouterr().out
