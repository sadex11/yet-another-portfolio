"""Argument parsing, config overrides and exit codes for `cli sync`."""

from __future__ import annotations

import argparse
import logging
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from yap.core import cli
from yap.core.commands import sync_cmd
from yap.core.config import Config, load_config
from yap.core.logging_setup import LOGGER_NAME
from yap.core.models import JobResult, PriceSource, TxType
from yap.core.sync.jobs import job_factories
from yap.core.sync.jobs_fx import FxJob
from yap.core.sync.jobs_prices import PricesJob
from yap.core.sync.orchestrator import all_jobs
from tests.core.conftest import Seeder


@pytest.fixture
def config(sample_config: Path, tmp_path: Path) -> Config:
    """The parsed sample config, logging into ``tmp_path`` instead of ``/tmp``."""
    loaded = load_config()
    return replace(loaded, sync=replace(loaded.sync, log_dir=tmp_path / "logs"))


@pytest.fixture(autouse=True)
def _drop_installed_handlers() -> Iterator[None]:
    """``setup_logging`` installs handlers on a process-wide logger; undo that.

    The file handler holds a file inside ``tmp_path`` open, and the logger
    outlives the test, so a later test would keep writing into a directory
    pytest has already removed.
    """
    yield
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)


def parse(argv: list[str]) -> argparse.Namespace:
    return cli.build_parser().parse_args(argv)


def test_registry_holds_the_phase_two_jobs() -> None:
    assert {"fx", "prices"} <= set(job_factories())


def test_every_known_job_has_a_factory() -> None:
    """A requested name with no factory is a config failure, so none may be missing."""
    assert set(job_factories()) == set(all_jobs())


def test_sync_is_registered_with_its_flags() -> None:
    assert cli.SUBCOMMANDS["sync"].handler is sync_cmd.run

    args = parse(["sync"])
    assert args.jobs == "all"
    assert args.since is None and args.assets == "" and args.timeout is None
    assert args.dry_run is False and args.json_logs is False and args.verbose is False
    assert args.explain is False


def test_flags_are_parsed() -> None:
    args = parse(
        [
            "sync",
            "--jobs",
            "fx,prices",
            "--since",
            "2024-01-01",
            "--assets",
            "IJKL,BTC",
            "--timeout",
            "90",
            "--dry-run",
            "--explain",
            "--json-logs",
            "-v",
        ]
    )

    assert args.jobs == "fx,prices"
    assert args.since == "2024-01-01"
    assert args.assets == "IJKL,BTC"
    assert args.timeout == 90.0
    assert args.dry_run and args.json_logs and args.verbose
    assert args.explain


def test_run_passes_parsed_options_into_the_context(
    monkeypatch: pytest.MonkeyPatch, config: Config, core_db: Path
) -> None:
    seen: dict[str, object] = {}

    class FakeJob:
        name = "fx"

        async def run(self, ctx: object) -> JobResult:
            seen["since"] = ctx.since  # type: ignore[attr-defined]
            seen["dry_run"] = ctx.dry_run  # type: ignore[attr-defined]
            seen["asset_filter"] = ctx.asset_filter  # type: ignore[attr-defined]
            seen["timeout"] = ctx.config.sync.job_timeout_seconds  # type: ignore[attr-defined]
            seen["db_path"] = ctx.db_path  # type: ignore[attr-defined]
            return JobResult(job="fx", status="success")

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    monkeypatch.setattr(
        sync_cmd, "job_factories", lambda: {"fx": lambda ctx: FakeJob()}
    )

    code = sync_cmd.run(
        parse(
            [
                "sync",
                "--jobs",
                "fx",
                "--since",
                "2024-01-01",
                "--assets",
                "IJKL",
                "--timeout",
                "12",
            ]
        )
    )

    assert code == 0
    assert seen == {
        "since": "2024-01-01",
        "dry_run": False,
        "asset_filter": ("IJKL",),
        "timeout": 12,
        "db_path": core_db,
    }


def test_run_returns_the_orchestrator_exit_code(
    monkeypatch: pytest.MonkeyPatch, config: Config, core_db: Path
) -> None:
    class FailingJob:
        name = "fx"

        async def run(self, ctx: object) -> JobResult:
            raise RuntimeError("boom")

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    monkeypatch.setattr(
        sync_cmd, "job_factories", lambda: {"fx": lambda ctx: FailingJob()}
    )

    assert sync_cmd.run(parse(["sync", "--jobs", "fx"])) == 3


def test_an_unknown_job_name_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)

    assert sync_cmd.run(parse(["sync", "--jobs", "nope"])) == 2


@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_timeout_that_is_not_positive_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch, config: Config, value: str
) -> None:
    """``--timeout 0`` would expire every job instantly; the config rejects it too."""
    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)

    assert sync_cmd.run(parse(["sync", "--jobs", "fx", "--timeout", value])) == 2


def test_a_log_dir_that_cannot_be_created_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A misconfigured log path is a configuration problem, not a failed run."""
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("", encoding="utf-8")
    broken = replace(config, sync=replace(config.sync, log_dir=blocked / "logs"))
    monkeypatch.setattr(sync_cmd, "load_config", lambda: broken)

    assert sync_cmd.run(parse(["sync"])) == 2
    assert str(blocked / "logs") in capsys.readouterr().err


def test_the_config_is_loaded_once_and_passed_down(
    monkeypatch: pytest.MonkeyPatch, config: Config, core_db: Path
) -> None:
    """``target_db`` must take the config it was given, not load a second one."""

    class QuietJob:
        name = "ibkr"

        async def run(self, ctx: object) -> JobResult:
            return JobResult(job="ibkr", status="skipped")

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    # The registered ``ibkr`` factory builds the real importer, which would go
    # to the Flex service; this test is about the config, not about a broker.
    monkeypatch.setattr(
        sync_cmd, "job_factories", lambda: {"ibkr": lambda ctx: QuietJob()}
    )

    def explode(*args: object, **kwargs: object) -> Config:
        raise AssertionError("the config is loaded once and passed down")

    monkeypatch.setattr(cli, "load_config", explode)

    assert sync_cmd.run(parse(["sync", "--jobs", "ibkr"])) == 0


def test_a_missing_config_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> Config:
        raise FileNotFoundError("~/.config/yap/config.toml")

    monkeypatch.setattr(sync_cmd, "load_config", explode)

    with pytest.raises(SystemExit) as excinfo:
        raise SystemExit(sync_cmd.run(parse(["sync"])))
    assert excinfo.value.code == 2


def test_jobs_all_runs_every_registered_job(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    conn: sqlite3.Connection,
) -> None:
    """``--jobs all`` is the default, and every name in it reaches the journal.

    The jobs themselves are faked: the four brokers are registered with their
    real importers now, and this test is about the command resolving ``all``,
    not about a broker. ``tests/core/sync/test_sync_end_to_end.py`` covers the
    registry itself.
    """

    class FakeJob:
        def __init__(self, name: str) -> None:
            self.name = name

        async def run(self, ctx: object) -> JobResult:
            return JobResult(job=self.name, status="success", rows_written=1)

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    monkeypatch.setattr(
        sync_cmd,
        "job_factories",
        lambda: {name: (lambda ctx, n=name: FakeJob(n)) for name in all_jobs()},
    )

    assert sync_cmd.run(parse(["sync"])) == 0

    rows = conn.execute("SELECT job, status FROM sync_runs ORDER BY job").fetchall()
    assert sorted(r["job"] for r in rows if r["status"] == "success") == sorted(
        all_jobs()
    )


def test_the_summary_names_the_database_and_nothing_else_from_the_config(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    core_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The one config value the CLI may print is the database file."""

    class QuietJob:
        name = "ibkr"

        async def run(self, ctx: object) -> JobResult:
            return JobResult(job="ibkr", status="skipped")

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    # As above: the real ``ibkr`` factory would reach the Flex service, and what
    # is under test is the summary line, not the broker.
    monkeypatch.setattr(
        sync_cmd, "job_factories", lambda: {"ibkr": lambda ctx: QuietJob()}
    )

    assert sync_cmd.run(parse(["sync", "--jobs", "ibkr"])) == 0

    printed = capsys.readouterr().out
    assert str(core_db) in printed
    assert "ibkr" in printed and "skipped" in printed
    assert (
        config.section("ib")["token"] and config.section("ib")["token"] not in printed
    )
    assert str(config.sync.log_dir) not in printed


def test_explain_plans_every_job_without_fetching(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    seed: Seeder,
    core_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--explain`` names each asset's window, the FX quotes and why one is
    skipped -- and never reaches the network to work any of it out.
    """
    priced_eur = seed.asset(identifier="AAA", price_source=PriceSource.YFINANCE)
    priced_usd = seed.asset(
        identifier="BBB", currency="USD", price_source=PriceSource.YFINANCE
    )
    # Default price_source is PriceSource.NONE and no isin: unpriced.
    seed.asset(identifier="CCC")
    seed.tx(
        asset_id=priced_eur,
        date="2024-01-01",
        type=TxType.BUY,
        amount=100,
        quantity=1,
    )
    seed.tx(
        asset_id=priced_usd,
        date="2024-02-01",
        type=TxType.BUY,
        amount=100,
        currency="USD",
        quantity=1,
    )

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)

    with (
        mock.patch("yap.core.sources.http.fetch_with_retry") as fetch_with_retry,
        mock.patch.object(FxJob, "_fetch") as fx_fetch,
        mock.patch.object(PricesJob, "_fetch_one") as prices_fetch_one,
    ):
        code = sync_cmd.run(parse(["sync", "--jobs", "fx,prices", "--explain"]))

    assert code == 0
    fetch_with_retry.assert_not_called()
    fx_fetch.assert_not_called()
    prices_fetch_one.assert_not_called()

    printed = capsys.readouterr().out
    # Each priced asset is named with its planned window.
    assert "etf:AAA" in printed and "2024-01-01" in printed
    assert "etf:BBB" in printed and "2024-02-01" in printed
    # The FX quote USD needs converting is named.
    assert "USD" in printed
    # The unpriced asset is named, with why it is skipped.
    assert "etf:CCC" in printed
    assert "no price source configured" in printed


def test_explain_never_opens_an_http_session(
    monkeypatch: pytest.MonkeyPatch, config: Config, core_db: Path
) -> None:
    """``--explain`` must not even build the session ``--dry-run`` would."""

    def explode(*args: object, **kwargs: object) -> None:
        raise AssertionError("--explain must not open a network session")

    monkeypatch.setattr(sync_cmd, "load_config", lambda: config)
    monkeypatch.setattr("yap.core.sources.http.make_session", explode)

    assert sync_cmd.run(parse(["sync", "--jobs", "fx,prices", "--explain"])) == 0
