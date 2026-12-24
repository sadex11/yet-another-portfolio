"""The CLI: three subcommands, five exit codes, one registration point."""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from yap.core import cli
from yap.core.config import ConfigError
from yap.core.db.connection import DB_ENV_VAR, connect
from yap.core.models import AssetClass, PriceSource, TxType
from yap.core.repositories import sync_runs as sync_runs_repo
from tests.core.conftest import Seeder


#: Credentials ``SAMPLE_CONFIG_TOML`` puts in the config file. None of them may
#: ever reach a terminal: the database path is the only config value a report is
#: allowed to show. (``private_key`` is left out only because ``private`` is a
#: substring of the macOS temp path every test database lives under.)
_SECRETS: tuple[str, ...] = (
    "test-token",
    "fund_house-user",
    "fund_house-password",
    "bond_shop-user",
    "bond_shop-password",
)


def _record_prices_success(conn: sqlite3.Connection) -> None:
    """Journal a successful ``prices`` run so freshness can be judged fresh.

    ``read_api.is_stale`` demands both halves of the promise: a recent close
    *and* a prices job that succeeded since. A seeded close alone is stale.
    """
    run_id = sync_runs_repo.start(conn, sync_runs_repo.PRICES_JOB)
    sync_runs_repo.finish(conn, run_id, "success", rows_written=1)


def test_exit_codes_match_the_spec() -> None:
    assert (
        cli.EXIT_OK,
        cli.EXIT_PARTIAL,
        cli.EXIT_CONFIG,
        cli.EXIT_FAILED,
        cli.EXIT_LOCKED,
    ) == (0, 1, 2, 3, 4)


def test_init_db_creates_the_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "yap.db"
    monkeypatch.setenv(DB_ENV_VAR, str(target))

    assert cli.main(["init-db"]) == cli.EXIT_OK

    conn = connect(target)
    try:
        assert (
            conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 7
        )
    finally:
        conn.close()
    assert str(target) in capsys.readouterr().out


def test_init_db_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))

    assert cli.main(["init-db"]) == cli.EXIT_OK
    assert cli.main(["init-db"]) == cli.EXIT_OK


def test_init_db_honours_the_db_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DB_ENV_VAR, raising=False)
    target = tmp_path / "explicit.db"

    assert cli.main(["--db", str(target), "init-db"]) == cli.EXIT_OK
    assert target.is_file()


def test_the_db_flag_outranks_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit flag states an intent the ambient environment cannot."""
    from_env = tmp_path / "from-env.db"
    from_flag = tmp_path / "from-flag.db"
    monkeypatch.setenv(DB_ENV_VAR, str(from_env))

    assert cli.main(["--db", str(from_flag), "init-db"]) == cli.EXIT_OK
    assert from_flag.is_file()
    assert not from_env.exists()


def test_init_db_reports_an_unsupported_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.db.connection.MIN_SQLITE_VERSION", (99, 0, 0))

    assert cli.main(["init-db"]) == cli.EXIT_CONFIG
    assert "99.0.0" in capsys.readouterr().err


def _seed_legacy(path: Path) -> None:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute(
            "INSERT INTO etf (id, ticker, name, date, quantity, price, currency, "
            "price_usd, price_eur, price_czk) "
            "VALUES (1, 'ABCD', '', '2025-09-26', 4, 200.0, 'EUR', 0, 0, 0)"
        )
    finally:
        conn.close()


def test_status_reports_counts_and_freshness(
    conn: sqlite3.Connection,
    seed: Seeder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asset_id = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD")
    seed.tx(asset_id=asset_id, date="2026-09-10", type=TxType.BUY, amount=100.0)
    seed.price(asset_id=asset_id, date="2026-09-10", close=10.0)
    _record_prices_success(conn)

    code = cli.main(["status", "--as-of", "2026-09-10"])

    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "assets" in out and "1" in out
    assert "2026-09-10" in out
    assert "prices" in out


def test_status_is_partial_when_the_data_is_stale(
    conn: sqlite3.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["status", "--as-of", "2026-09-10"])

    assert code == cli.EXIT_PARTIAL
    assert "stale" in capsys.readouterr().out.lower()


def test_status_is_partial_when_a_job_last_failed(
    conn: sqlite3.Connection, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    asset_id = seed.asset(asset_class=AssetClass.ETF, identifier="ABCD")
    seed.price(asset_id=asset_id, date="2026-09-10", close=10.0)
    _record_prices_success(conn)
    run_id = sync_runs_repo.start(conn, "fx")
    sync_runs_repo.finish(conn, run_id, "failed", details={"error": "boom"})

    code = cli.main(["status", "--as-of", "2026-09-10"])

    assert code == cli.EXIT_PARTIAL
    assert "fx" in capsys.readouterr().out


def test_status_lists_price_coverage_gaps(
    conn: sqlite3.Connection, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    seed.asset(
        asset_class=AssetClass.ETF,
        identifier="GAPPY",
        price_source=PriceSource.JUSTETF,
    )

    cli.main(["status", "--as-of", "2026-09-10"])

    out = capsys.readouterr().out
    assert "GAPPY" in out
    assert "no prices" in out


def test_status_names_a_priced_asset_whose_last_close_is_behind(
    conn: sqlite3.Connection, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    """ "No prices at all" and "stopped a week ago" are different gaps."""
    behind = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="STALE",
        price_source=PriceSource.JUSTETF,
    )
    current = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="FRESH",
        price_source=PriceSource.JUSTETF,
    )
    seed.price(asset_id=behind, date="2026-09-01", close=10.0)
    seed.price(asset_id=current, date="2026-09-10", close=11.0)
    _record_prices_success(conn)

    code = cli.main(["status", "--as-of", "2026-09-10"])

    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "STALE" in out
    assert "last close 2026-09-01" in out
    assert "FRESH" not in out


def test_status_never_prints_a_credential_from_the_config(
    conn: sqlite3.Connection,
    sample_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The DB path is the only config value any report is allowed to show."""
    assert "test-token" in sample_config.read_text(encoding="utf-8")

    cli.main(["status", "--as-of", "2026-09-10"])

    captured = capsys.readouterr()
    for secret in _SECRETS:
        assert secret not in captured.out
        assert secret not in captured.err


def test_status_reports_fx_coverage(
    conn: sqlite3.Connection, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    seed.fx("2026-01-02", "CZK", 25.0)
    seed.fx("2026-09-10", "CZK", 24.5)

    cli.main(["status", "--as-of", "2026-09-10"])

    out = capsys.readouterr().out
    assert "CZK" in out
    assert "2026-01-02" in out


def test_status_warns_when_an_asset_currency_disagrees_with_its_prices(
    conn: sqlite3.Connection, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    asset_id = seed.asset(
        asset_class=AssetClass.STOCK, identifier="PEN.WA", currency="CZK"
    )
    seed.price(asset_id=asset_id, date="2026-09-10", close=100.0, currency="PLN")

    cli.main(["status", "--as-of", "2026-09-10"])

    assert "PEN.WA" in capsys.readouterr().out


def test_status_on_a_schemaless_database_asks_for_init_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "empty.db"
    sqlite3.connect(target).close()
    monkeypatch.setenv(DB_ENV_VAR, str(target))

    code = cli.main(["status"])

    assert code == cli.EXIT_CONFIG
    assert "init-db" in capsys.readouterr().err


def test_status_does_not_create_a_missing_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reporting on a database must never be the thing that creates it."""
    target = tmp_path / "nested" / "absent.db"
    monkeypatch.setenv(DB_ENV_VAR, str(target))

    code = cli.main(["status"])

    assert code == cli.EXIT_CONFIG
    assert "init-db" in capsys.readouterr().err
    assert not target.exists()
    assert not target.parent.exists()


def test_status_rejects_an_unparseable_as_of(
    conn: sqlite3.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["status", "--as-of", "yesterday"])

    assert code == cli.EXIT_CONFIG
    assert "--as-of" in capsys.readouterr().err


def test_a_locked_database_exits_with_four(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """SQLITE_BUSY carries the error code even when the message does not."""

    def locked(*args: object, **kwargs: object) -> None:
        error = sqlite3.OperationalError("Datenbank ist gesperrt")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.cli.apply_migrations", locked)

    assert cli.main(["init-db"]) == cli.EXIT_LOCKED
    assert "locked" in capsys.readouterr().err.lower()


def test_a_lock_without_an_error_code_is_still_recognised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The message is the fallback for a driver that sets no code."""

    def locked(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.cli.apply_migrations", locked)

    assert cli.main(["init-db"]) == cli.EXIT_LOCKED


def test_another_operational_error_exits_with_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("no such column: nope")

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.cli.apply_migrations", broken)

    assert cli.main(["init-db"]) == cli.EXIT_FAILED
    assert "no such column" in capsys.readouterr().err


def test_an_unopenable_database_exits_with_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad path or permission problem is a config mistake, not a lock."""

    def unopenable(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.cli.apply_migrations", unopenable)

    assert cli.main(["init-db"]) == cli.EXIT_CONFIG
    assert "unable to open database file" in capsys.readouterr().err


def test_a_configuration_error_exits_with_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreadable(*args: object, **kwargs: object) -> None:
        raise ConfigError("bad config")

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "yap.db"))
    monkeypatch.setattr("yap.core.cli.load_config", unreadable)

    assert cli.main(["init-db"]) == cli.EXIT_CONFIG
    assert "bad config" in capsys.readouterr().err


def test_no_subcommand_prints_help_and_fails(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main([]) == cli.EXIT_CONFIG
    assert "usage" in capsys.readouterr().out.lower()


def test_an_unknown_subcommand_exits_with_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["nope"]) == cli.EXIT_CONFIG
    assert "usage" in capsys.readouterr().err.lower()


def test_help_exits_with_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == cli.EXIT_OK
    assert "init-db" in capsys.readouterr().out


def test_later_plans_can_register_a_subcommand_without_editing_the_parser() -> None:
    """``sync`` arrived exactly this way, so the verb here is a stand-in name.

    Registering ``sync`` again would now collide with the real one -- which is
    the point of :func:`cli.register` -- and deleting it afterwards would take
    the real verb out of ``SUBCOMMANDS`` for every test that follows.
    """
    calls: list[str] = []

    def add_arguments(parser: object) -> None:
        parser.add_argument("--jobs", default="all")  # type: ignore[attr-defined]

    def handler(args: object) -> int:
        calls.append(str(getattr(args, "jobs")))
        return cli.EXIT_OK

    command = cli.Subcommand(
        name="demo",
        help="a verb a later plan adds",
        add_arguments=add_arguments,
        handler=handler,
    )
    cli.register(command)
    try:
        assert cli.main(["demo", "--jobs", "fx"]) == cli.EXIT_OK
        assert calls == ["fx"]
        assert cli.SUBCOMMANDS["demo"].handler is handler
        assert cli.build_parser().parse_args(["demo"]).jobs == "all"
    finally:
        del cli.SUBCOMMANDS["demo"]


def test_registering_a_name_twice_is_refused() -> None:
    """Two modules claiming one verb is a wiring bug, not a silent override."""
    command = cli.Subcommand(
        name="status",
        help="a second status",
        add_arguments=lambda parser: None,
        handler=lambda args: cli.EXIT_OK,
    )

    with pytest.raises(ValueError, match="already registered"):
        cli.register(command)

    assert cli.SUBCOMMANDS["status"].handler is not command.handler


def test_a_duplicate_name_can_be_replaced_on_purpose() -> None:
    original = cli.SUBCOMMANDS["status"]
    command = cli.Subcommand(
        name="status",
        help="a second status",
        add_arguments=lambda parser: None,
        handler=lambda args: cli.EXIT_OK,
    )

    cli.register(command, replace=True)
    try:
        assert cli.SUBCOMMANDS["status"] is command
    finally:
        cli.register(original, replace=True)


def test_a_verb_registered_elsewhere_is_visible_under_dash_m(tmp_path: Path) -> None:
    """``-m`` makes a second module object; the entry point must not use it.

    A verb registered by another module fills in the *imported*
    ``yap.core.cli.SUBCOMMANDS``, so a ``__main__`` block that called
    its own ``main()`` would build the parser from an empty-ish dict and the
    verb would simply not exist.
    """
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "sitecustomize.py").write_text(
        "from yap.core.cli import Subcommand, register\n"
        "register(\n"
        "    Subcommand(\n"
        "        name='from-elsewhere',\n"
        "        help='registered by another module',\n"
        "        add_arguments=lambda parser: None,\n"
        "        handler=lambda args: 0,\n"
        "    )\n"
        ")\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [sys.executable, "-m", "yap.core.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/bin:/bin",
            "YAP_DB": str(tmp_path / "x.db"),
            "PYTHONPATH": f"{tmp_path}:{root}",
        },
        cwd=root,
    )

    assert completed.returncode == 0, completed.stderr
    assert "from-elsewhere" in completed.stdout


def test_target_db_is_the_one_way_a_handler_resolves_its_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from_env = tmp_path / "from-env.db"
    from_flag = tmp_path / "from-flag.db"
    monkeypatch.setenv(DB_ENV_VAR, str(from_env))

    parser = cli.build_parser()

    assert cli.target_db(parser.parse_args(["status"])) == from_env
    assert (
        cli.target_db(parser.parse_args(["--db", str(from_flag), "status"]))
        == from_flag
    )
    assert "target_db" in dir(cli)


def test_target_db_expands_a_tilde(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/someone")
    parser = cli.build_parser()

    resolved = cli.target_db(parser.parse_args(["--db", "~/yap.db", "status"]))

    assert resolved == Path("/home/someone/yap.db")


def test_verbose_raises_the_project_logger_and_leaves_root_alone(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """DEBUG on root makes urllib3 print the headers a Flex token rides in."""
    root_level = logging.getLogger().level
    try:
        cli.main(["--verbose", "status", "--as-of", "2026-09-10"])

        assert logging.getLogger("yap").level == logging.DEBUG
        assert logging.getLogger().level != logging.DEBUG

        cli.main(["status", "--as-of", "2026-09-10"])

        assert logging.getLogger("yap").level == logging.INFO
    finally:
        logging.getLogger().setLevel(root_level)
        logging.getLogger("yap").setLevel(logging.NOTSET)
