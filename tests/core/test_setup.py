"""``cli setup``: config file, own connectors, connector repositories."""

import sqlite3
import subprocess
import tomllib
from pathlib import Path

import pytest

from yap.core import cli, connectors, setup
from yap.core.commands import setup_cmd
from yap.core.imports import import_file


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cfg" / "config.toml"
    monkeypatch.setenv("YAP_CONFIG", str(path))
    monkeypatch.delenv(connectors.PATH_ENV, raising=False)
    return path


def answers(monkeypatch: pytest.MonkeyPatch, *values: str) -> None:
    queue = list(values)
    monkeypatch.setattr("builtins.input", lambda _prompt: queue.pop(0))


def run(*argv: str) -> int:
    return setup_cmd.run(cli.build_parser().parse_args(["setup", *argv]))


def init(tmp_path: Path) -> None:
    assert (
        run("init", "--db", str(tmp_path / "data" / "y.db"), "--currencies", "eur") == 0
    )


def test_init_writes_a_private_file_once(tmp_path: Path, home: Path) -> None:
    init(tmp_path)
    first = home.read_text()
    init(tmp_path)

    assert home.read_text() == first
    assert home.stat().st_mode & 0o777 == 0o600
    assert tomllib.loads(first)["sync"]["display_currencies"] == ["EUR"]


def test_set_values_keeps_comments_and_other_keys(tmp_path: Path, home: Path) -> None:
    init(tmp_path)
    home.write_text(home.read_text() + '\n[bank]\n# mine\nuser = "a"\nother = 1\n')

    setup.set_values("bank", {"user": 'b"\\', "password": "p"})

    text = home.read_text()
    assert "# mine" in text
    assert tomllib.loads(text)["bank"] == {"user": 'b"\\', "password": "p", "other": 1}


def test_a_file_connector_is_created_from_a_sample_and_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conn: sqlite3.Connection
) -> None:
    init(tmp_path)
    sample = tmp_path / "export.csv"
    sample.write_text(
        "My statement\nBooking date;Amount;Type;Currency\n"
        "05.01.2026;-10,50;Invest;EUR\n06.01.2026;0,20;Gain;EUR\n"
    )
    # date amount type currency id symbol isin name quantity price, class,
    # currency, then the two type words sorted.
    answers(monkeypatch, *[""] * 10, "p2p", "EUR", "INTEREST", "BUY")

    assert (
        run(
            "add",
            "my_lender",
            "--label",
            "My lender",
            "--kind",
            "file",
            "--sample",
            str(sample),
        )
        == 0
    )

    report = import_file(conn, sample.read_bytes(), "export.csv")
    assert report.detected_format == "my_lender"
    assert (report.inserted, report.errors) == (2, [])


@pytest.mark.parametrize("kind", ["browser", "script", "api"])
def test_skeletons_load(tmp_path: Path, kind: str) -> None:
    init(tmp_path)

    assert run("add", f"new_{kind}", "--label", "New", "--kind", kind) == 0

    connector = connectors.get(f"new_{kind}")
    if kind == "api":
        assert connectors.module(connector, "sync").build
    else:
        assert connector.download is not None
    if kind == "script":
        assert connectors.module(connector, "browser").download


@pytest.mark.parametrize("name", ["Bad Name", "../x", "ibkr"])
def test_a_bad_or_taken_name_is_refused(tmp_path: Path, name: str) -> None:
    init(tmp_path)

    assert run("add", name, "--label", "x", "--kind", "api") == 2


def test_a_secret_is_stored_and_never_printed(
    tmp_path: Path,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    init(tmp_path)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "CANARY")

    assert run("secret", "ibkr") == 0

    assert tomllib.loads(home.read_text())["ib"]["token"] == "CANARY"
    assert "CANARY" not in capsys.readouterr().out


def git(cwd: Path, *argv: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *argv],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_a_connector_repo_is_pinned_and_updated_only_on_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init(tmp_path)
    origin = tmp_path / "extras"
    folder = origin / "connectors" / "extra"
    folder.mkdir(parents=True)
    (folder / "connector.toml").write_text('label = "Extra"\n')
    git(origin, "init", "-q", "-b", "main")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "one")

    assert run("add-repo", str(origin)) == 0
    assert connectors.get("extra").label == "Extra"

    (folder / "connector.toml").write_text('label = "Changed"\n')
    git(origin, "commit", "-qam", "two")
    assert connectors.get("extra").label == "Extra"

    answers(monkeypatch, "n")
    assert run("update-repo", "extras") == 0
    assert connectors.get("extra").label == "Extra"

    answers(monkeypatch, "y")
    assert run("update-repo", "extras") == 0
    assert connectors.get("extra").label == "Changed"
