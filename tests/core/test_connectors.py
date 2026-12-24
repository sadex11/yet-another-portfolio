"""Connector folders: discovery, order and the mistakes that must be loud."""

import sqlite3
from pathlib import Path

import pytest

from yap.core import connectors, imports
from yap.core.repositories import download_runs


def _write(root: Path, name: str, body: str) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "connector.toml").write_text(body)


@pytest.fixture
def extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "extra"
    root.mkdir()
    monkeypatch.setenv(connectors.PATH_ENV, str(root))
    return root


def test_a_connector_outside_the_repository_is_usable(
    extra: Path, conn: sqlite3.Connection
) -> None:
    _write(extra, "example_bank", 'label = "Example"\norder = 1\n[download]\n')

    assert next(iter(connectors.downloads())) == "example_bank"
    settings = connectors.download_settings("example_bank")
    assert (settings.site, settings.output, settings.files) == ("Example", "file", 1)
    # No schema change is needed to journal a new provider.
    download_runs.start(conn, "example_bank", "2026-10-10", "2026-11-10")


def test_a_connector_without_a_download_has_no_button(extra: Path) -> None:
    _write(extra, "api_only", 'label = "API only"\n')

    assert "api_only" in connectors.load()
    assert "api_only" not in connectors.downloads()


@pytest.mark.parametrize(
    ("name", "body", "message"),
    [
        ("Bad-Name", 'label = "x"\n', "bad connector name"),
        ("nolabel", "order = 1\n", "label"),
        ("broken", "label = \n", "cannot read"),
        ("odd", 'label = "x"\n[download]\noutput = "pdf"\n', "output"),
        ("odd", 'label = "x"\n[download]\nfiles = 0\n', "files"),
        ("odd", 'label = "x"\norder = "1"\n', "order"),
    ],
)
def test_a_bad_manifest_is_an_error(
    extra: Path, name: str, body: str, message: str
) -> None:
    _write(extra, name, body)

    with pytest.raises(connectors.ConnectorError, match=message):
        connectors.load()


def test_the_same_name_twice_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _write(one, "twin", 'label = "1"\n')
    _write(two, "twin", 'label = "2"\n')
    monkeypatch.setenv(connectors.PATH_ENV, f"{one}:{two}")

    with pytest.raises(connectors.ConnectorError, match="defined twice"):
        connectors.load()


def test_a_missing_configured_directory_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(connectors.PATH_ENV, str(tmp_path / "nowhere"))

    with pytest.raises(connectors.ConnectorError, match="no such connector directory"):
        connectors.load()


IMPORTER = """
from yap.core.models import AssetClass, LedgerRecord, NewAsset, TxType


def detect(upload):
    return upload.csv_columns == ["day", "eur"]


def parse(conn, upload, options):
    asset = NewAsset(AssetClass.P2P, options.platform, "EUR")
    rows = upload.data.decode().splitlines()[1:]
    records = [
        LedgerRecord(asset, day, TxType.INTEREST, float(eur), "EUR", f"{day}:{eur}")
        for day, eur in (row.split(",") for row in rows)
    ]
    return records, []
"""


def test_an_outside_connector_imports_its_own_files(
    extra: Path, conn: sqlite3.Connection
) -> None:
    _write(extra, "example_bank", 'label = "Example Bank"\n[import]\n')
    (extra / "example_bank" / "importer.py").write_text(IMPORTER)
    data = b"day,eur\n2026-10-01,1.5\n"

    assert imports.detect_format(data, "x.csv") == "example_bank"
    assert imports.import_file(conn, data, "x.csv").inserted == 1
    source = conn.execute("SELECT source FROM transactions").fetchone()[0]
    assert source == "Example Bank"


def test_a_broken_importer_is_an_error(extra: Path) -> None:
    _write(extra, "half", 'label = "Half"\n[import]\npriority = 1\n')
    (extra / "half" / "importer.py").write_text("def broken(:")

    with pytest.raises(connectors.ConnectorError, match="cannot load"):
        imports.detect_format(b"a\n1\n", "x.csv")


def test_an_import_table_with_no_reader_yet_is_left_out(extra: Path) -> None:
    _write(extra, "half", 'label = "Half"\n[import]\npriority = 1\n')

    assert "half" not in connectors.importers()
    assert imports.detect_format(b"a\n1\n", "x.csv") is None
