"""The scripted driver's outcomes, without a browser."""

from datetime import date
from pathlib import Path

import pytest

from yap.core.downloads import script

FROM, TO = date(2026, 11, 1), date(2026, 12, 1)


def run_with(monkeypatch: pytest.MonkeyPatch, outcome: object) -> script.ScriptRun:
    async def fake(self: script.ScriptRun, date_from: date, date_to: date) -> object:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(script.ScriptRun, "_download", fake)
    return script.ScriptRun("lender_a")


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        ([Path("a.csv")], "ok"),
        ({"balance": 1}, "ok"),
        (script.LoginRequired("log in"), "login_required"),
        (TimeoutError(), "error"),
        (RuntimeError("boom"), "error"),
    ],
)
def test_every_outcome_becomes_a_status(
    monkeypatch: pytest.MonkeyPatch, outcome: object, status: str
) -> None:
    run = run_with(monkeypatch, outcome)

    assert run.run(FROM, TO, 5).status == status


def test_the_files_the_script_returns_are_collected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = run_with(monkeypatch, ["a.csv"])
    run.run(FROM, TO, 5)

    assert run.collect(set(), 1) == [Path("a.csv")]


def test_each_connector_gets_its_own_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(script.PROFILES_ENV, str(tmp_path))

    assert script.profile_dir("x") == tmp_path / "x"
