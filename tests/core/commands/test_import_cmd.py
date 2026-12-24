"""`cli import {lender_a,lender_b,...} FILE` delegates to core.imports and reports honestly."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from yap.core import cli
from yap.core.commands import import_cmd
from yap.core.config import Config, load_config
from yap.core.imports import ImportReport

LENDER_A_COLUMNS = ("ID", "Date", "Type", "Amount", "Currency")


@pytest.fixture
def config(sample_config: Path) -> Config:
    """The parsed sample config, which carries the Broker X symbol map."""
    return load_config()


def parse(argv: list[str]) -> argparse.Namespace:
    return cli.build_parser().parse_args(argv)


def lender_a_workbook(path: Path, rows: list[tuple[object, ...]]) -> Path:
    """Write a minimal Lender A export, so no test ever reads a real one."""
    pd.DataFrame(rows, columns=list(LENDER_A_COLUMNS)).to_excel(path, index=False)
    return path


GOOD_ROWS: list[tuple[object, ...]] = [
    ("tx-1", "2025-09-01", "BUY", -100.0, "EUR"),
    ("tx-2", "2025-09-02", "INTEREST", 1.25, "EUR"),
]


def test_import_is_registered_with_its_arguments(tmp_path: Path) -> None:
    assert cli.SUBCOMMANDS["import"].handler is import_cmd.run

    args = parse(["import", "lender_a", str(tmp_path / "f.xlsx")])
    assert args.format == "lender_a"
    assert args.file == str(tmp_path / "f.xlsx")
    assert args.platform is None and args.currency is None and args.min_date is None


def test_run_passes_the_options_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    seen: dict[str, object] = {}
    target = tmp_path / "statement.xlsx"
    target.write_bytes(b"workbook-bytes")

    def fake_import_file(
        conn: sqlite3.Connection,
        data: bytes,
        filename: str,
        platform_hint: str | None = None,
        **kwargs: object,
    ) -> ImportReport:
        seen.update(data=data, filename=filename, platform_hint=platform_hint, **kwargs)
        return ImportReport(
            detected_format="lender_a", parsed=4, inserted=3, skipped=1, errors=[]
        )

    monkeypatch.setattr(import_cmd, "import_file", fake_import_file)

    code = import_cmd.run(
        parse(
            [
                "import",
                "lender_a",
                str(target),
                "--platform",
                "Lender A",
                "--currency",
                "EUR",
                "--min-date",
                "2025-09-23",
            ]
        )
    )

    assert code == 0
    assert seen["data"] == b"workbook-bytes"
    assert seen["filename"] == "statement.xlsx"
    assert seen["platform_hint"] == "lender_a"
    assert seen["platform"] == "Lender A"
    assert seen["currency"] == "EUR"
    assert seen["min_date"] == "2025-09-23"


def test_defaults_match_the_core_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    seen: dict[str, object] = {}
    target = tmp_path / "cash.xlsx"
    target.write_bytes(b"x")

    def fake_import_file(
        conn: sqlite3.Connection,
        data: bytes,
        filename: str,
        platform_hint: str | None = None,
        **kwargs: object,
    ) -> ImportReport:
        seen.update(kwargs)
        return ImportReport(
            detected_format="broker_x", parsed=0, inserted=0, skipped=0, errors=[]
        )

    monkeypatch.setattr(import_cmd, "import_file", fake_import_file)

    assert import_cmd.run(parse(["import", "broker_x", str(target)])) == 0
    assert seen["currency"] == "EUR"
    assert seen["platform"] == "Broker X"
    assert seen["min_date"] is None


def test_the_database_comes_from_the_global_db_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    """``--db`` outranks ``$YAP_DB``, exactly as it does for every verb."""
    elsewhere = tmp_path / "other.db"
    import_cmd.connect(elsewhere).close()
    seen: dict[str, object] = {}

    def fake_import_file(
        conn: sqlite3.Connection, *args: object, **kwargs: object
    ) -> ImportReport:
        seen["db"] = conn.execute("PRAGMA database_list").fetchone()["file"]
        return ImportReport(
            detected_format="lender_a", parsed=0, inserted=0, skipped=0, errors=[]
        )

    monkeypatch.setattr(import_cmd, "import_file", fake_import_file)

    target = tmp_path / "statement.xlsx"
    target.write_bytes(b"x")
    code = import_cmd.run(
        parse(["--db", str(elsewhere), "import", "lender_a", str(target)])
    )

    assert code == 0
    assert seen["db"] == str(elsewhere)


def test_a_missing_file_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config
) -> None:

    assert (
        import_cmd.run(parse(["import", "lender_a", str(tmp_path / "gone.xlsx")])) == 2
    )


def test_a_directory_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config
) -> None:
    folder = tmp_path / "exports"
    folder.mkdir()

    assert import_cmd.run(parse(["import", "lender_a", str(folder)])) == 2


def test_an_empty_file_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "empty.xlsx"
    target.write_bytes(b"")

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 2
    assert str(target) in capsys.readouterr().err


def test_a_min_date_that_is_not_a_date_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config
) -> None:
    target = lender_a_workbook(tmp_path / "statement.xlsx", GOOD_ROWS)

    code = import_cmd.run(
        parse(["import", "fund_shop", str(target), "--min-date", "last tuesday"])
    )
    assert code == 2


def test_an_unrecognised_file_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    target = tmp_path / "notes.txt"
    target.write_bytes(b"x")
    monkeypatch.setattr(
        import_cmd,
        "import_file",
        lambda *a, **kw: ImportReport(
            detected_format=None,
            parsed=0,
            inserted=0,
            skipped=0,
            errors=["unknown format"],
        ),
    )

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 2


def test_a_format_the_headers_contradict_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    core_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``import_file`` raises when the hint disagrees; that is exit 2, not a traceback."""
    target = lender_a_workbook(tmp_path / "statement.xlsx", GOOD_ROWS)

    assert import_cmd.run(parse(["import", "broker_x", str(target)])) == 2
    assert "statement.xlsx" in capsys.readouterr().err


def test_rejected_rows_make_the_command_exit_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    target = tmp_path / "statement.xlsx"
    target.write_bytes(b"x")
    monkeypatch.setattr(
        import_cmd,
        "import_file",
        lambda *a, **kw: ImportReport(
            detected_format="broker_x",
            parsed=2,
            inserted=1,
            skipped=0,
            errors=["row 4: bad date"],
        ),
    )

    assert import_cmd.run(parse(["import", "broker_x", str(target)])) == 1


def test_only_the_first_few_reasons_are_printed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    core_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file that is wrong in a hundred ways must not bury the summary."""
    reasons = [f"row {index}: bad date" for index in range(40)]
    target = tmp_path / "statement.xlsx"
    target.write_bytes(b"x")
    monkeypatch.setattr(
        import_cmd,
        "import_file",
        lambda *a, **kw: ImportReport(
            detected_format="lender_a",
            parsed=40,
            inserted=0,
            skipped=0,
            errors=reasons,
        ),
    )

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 1

    err = capsys.readouterr().err
    assert err.count("bad date") == import_cmd.MAX_REPORTED_ERRORS
    assert f"{len(reasons) - import_cmd.MAX_REPORTED_ERRORS} more" in err


def test_a_real_workbook_lands_in_the_database(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    conn: sqlite3.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End to end through the real ``imports.import_file``: rows, summary, exit 0."""
    target = lender_a_workbook(tmp_path / "lender_a.xlsx", GOOD_ROWS)

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 0

    rows = conn.execute(
        "SELECT external_id, source FROM transactions ORDER BY external_id"
    ).fetchall()
    assert [row["external_id"] for row in rows] == ["Lender A:tx-1", "Lender A:tx-2"]
    assert {row["source"] for row in rows} == {"Lender A"}

    out = capsys.readouterr().out
    assert "lender_a" in out and "2 parsed" in out and "2 inserted" in out


def test_a_rerun_inserts_nothing_twice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    conn: sqlite3.Connection,
) -> None:
    """The second run is all duplicates -- skipped, not rejected, so still exit 0."""
    target = lender_a_workbook(tmp_path / "lender_a.xlsx", GOOD_ROWS)

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 0
    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 0
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 2


def test_a_bad_row_is_reported_while_the_good_ones_land(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    conn: sqlite3.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = lender_a_workbook(
        tmp_path / "lender_a.xlsx",
        [*GOOD_ROWS, ("tx-3", "not a date", "INVESTMENT", -5.0, "EUR")],
    )

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 1

    stored = {
        row["external_id"]
        for row in conn.execute("SELECT external_id FROM transactions").fetchall()
    }
    assert stored == {"Lender A:tx-1", "Lender A:tx-2"}
    assert "row 2" in capsys.readouterr().err


def test_the_summary_names_the_database_and_nothing_else_from_the_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Config,
    core_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The one config value this command may print is the database file."""
    target = lender_a_workbook(tmp_path / "lender_a.xlsx", GOOD_ROWS)

    assert import_cmd.run(parse(["import", "lender_a", str(target)])) == 0

    printed = capsys.readouterr()
    assert str(core_db) in printed.out
    assert (
        config.section("ib")["token"]
        and config.section("ib")["token"] not in printed.out + printed.err
    )
    assert str(config.sync.log_dir) not in printed.out + printed.err


def _capture_platform(
    monkeypatch: pytest.MonkeyPatch, config: Config, seen: dict[str, object]
) -> None:
    def fake_import_file(
        conn: sqlite3.Connection,
        data: bytes,
        filename: str,
        platform_hint: str | None = None,
        **kwargs: object,
    ) -> ImportReport:
        seen.update(platform_hint=platform_hint, **kwargs)
        return ImportReport(
            detected_format="lender_b", parsed=0, inserted=0, skipped=0, errors=[]
        )

    monkeypatch.setattr(import_cmd, "import_file", fake_import_file)


def test_import_lender_b_defaults_the_platform_to_lender_b(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    seen: dict[str, object] = {}
    target = tmp_path / "statement.csv"
    target.write_bytes(b"x")
    _capture_platform(monkeypatch, config, seen)

    assert import_cmd.run(parse(["import", "lender_b", str(target)])) == 0
    assert seen["platform_hint"] == "lender_b"
    assert seen["platform"] == "Lender B"


def test_an_explicit_platform_overrides_the_format_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config, core_db: Path
) -> None:
    seen: dict[str, object] = {}
    target = tmp_path / "statement.csv"
    target.write_bytes(b"x")
    _capture_platform(monkeypatch, config, seen)

    argv = ["import", "lender_b", str(target), "--platform", "Lender B2"]
    assert import_cmd.run(parse(argv)) == 0
    assert seen["platform"] == "Lender B2"
