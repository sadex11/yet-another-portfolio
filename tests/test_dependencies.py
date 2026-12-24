"""The declared runtime dependencies must match what the app actually imports."""

from __future__ import annotations

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def runtime_dependencies() -> list[str]:
    with PYPROJECT.open("rb") as handle:
        data = tomllib.load(handle)
    return [
        item.split(" ")[0].split(">")[0].split("=")[0]
        for item in data["project"]["dependencies"]
    ]


def test_altair_is_gone() -> None:
    assert "altair" not in runtime_dependencies()


def test_black_is_dev_only() -> None:
    with PYPROJECT.open("rb") as handle:
        data = tomllib.load(handle)
    assert "black" not in runtime_dependencies()
    assert "black" in data["tool"]["poetry"]["group"]["dev"]["dependencies"]


def test_pandas_and_plotly_are_explicit() -> None:
    declared = runtime_dependencies()
    assert "pandas" in declared
    assert "plotly" in declared


def test_beautifulsoup_stays_for_the_fund_shop_parser() -> None:
    assert "beautifulsoup4" in runtime_dependencies()
