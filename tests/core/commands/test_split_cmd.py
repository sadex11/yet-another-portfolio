"""``cli split list|add|delete``."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from yap.core import cli
from yap.core.models import AssetClass, PriceSource
from tests.core.conftest import Seeder


@pytest.fixture
def abcd(seed: Seeder) -> int:
    return seed.asset(
        identifier="ABCD", isin="XX0000000090", price_source=PriceSource.JUSTETF
    )


def test_add_list_and_delete_a_split(
    core_db: Path,
    conn: sqlite3.Connection,
    abcd: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        cli.main(["split", "add", "XX0000000090", "2026-10-26", "80", "--note", "x"])
        == cli.EXIT_OK
    )
    row = conn.execute("SELECT asset_id, date, ratio, source FROM splits").fetchone()
    assert tuple(row) == (abcd, "2026-10-26", 80.0, "manual")

    capsys.readouterr()
    assert cli.main(["split", "list"]) == cli.EXIT_OK
    assert "etf:ABCD  2026-10-26  x80  [manual]  (x)" in capsys.readouterr().out

    assert cli.main(["split", "delete", "ABCD", "2026-10-26"]) == cli.EXIT_OK
    assert conn.execute("SELECT COUNT(*) FROM splits").fetchone()[0] == 0


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["split", "add", "ABCD", "2026-10-26"], id="no-ratio"),
        pytest.param(["split", "add", "ABCD", "2026-10-26", "1"], id="ratio-one"),
        pytest.param(["split", "add", "ABCD", "26.10.2026", "80"], id="bad-date"),
        pytest.param(["split", "add", "NOPE", "2026-10-26", "80"], id="unknown"),
        pytest.param(["split", "add", "ABCD"], id="no-date"),
        pytest.param(["split", "delete", "ABCD", "2026-10-26"], id="nothing-there"),
    ],
)
def test_usage_errors_exit_with_the_config_code(
    core_db: Path, abcd: int, argv: list[str]
) -> None:
    assert cli.main(argv) == cli.EXIT_CONFIG


def test_an_ambiguous_identifier_needs_a_class(
    core_db: Path, conn: sqlite3.Connection, seed: Seeder, abcd: int
) -> None:
    seed.asset(asset_class=AssetClass.STOCK, identifier="ABCD")

    assert cli.main(["split", "add", "ABCD", "2026-10-26", "80"]) == cli.EXIT_CONFIG
    assert (
        cli.main(["split", "add", "ABCD", "2026-10-26", "80", "--class", "etf"])
        == cli.EXIT_OK
    )
    assert conn.execute("SELECT asset_id FROM splits").fetchone()[0] == abcd


def test_adding_twice_keeps_the_first(core_db: Path, abcd: int) -> None:
    assert cli.main(["split", "add", "ABCD", "2026-10-26", "80"]) == cli.EXIT_OK
    assert cli.main(["split", "add", "ABCD", "2026-10-26", "40"]) == cli.EXIT_CONFIG
