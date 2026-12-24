"""The declarative importer behind a connector's ``mapping.toml``."""

import sqlite3
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from yap.core import connectors, imports, mapping
from yap.core.imports import import_file
from yap.core.models import TxType

P2P = {
    "columns": {"date": "Day", "amount": "Sum", "type": "Kind"},
    "defaults": {"asset_class": "p2p"},
    "types": {"Repayment": "PRINCIPAL_REPAYMENT"},
}


def csv(text: str) -> imports.Upload:
    return imports.Upload(text.encode(), "statement.csv")


def parse(spec: mapping.Mapping_, upload: imports.Upload, **options: object):
    values = {
        "platform": "Lender",
        "currency": "EUR",
        "min_date": None,
        "symbol_map": {},
        **options,
    }
    return spec.parse(None, upload, imports.ParseOptions(**values))  # type: ignore[arg-type]


def test_rows_become_ledger_records_with_a_preamble_skipped() -> None:
    upload = csv(
        "Account statement\n\nDay,Sum,Kind\n2026-01-05,-100,BUY\n"
        "2026-02-05,10,Repayment\n2026-02-06,1,Mystery\n"
    )
    records, skipped = parse(mapping.parse_spec(P2P), upload)

    assert skipped == []
    assert [r.type for r in records] == [
        TxType.BUY,
        TxType.PRINCIPAL_REPAYMENT,
        TxType.UNKNOWN,
    ]
    assert [r.amount for r in records] == [-100.0, 10.0, 1.0]
    assert {r.asset.identifier for r in records} == {"Lender"}
    assert records[0].external_id.startswith("Lender:")


def test_identical_rows_without_an_id_are_two_payments() -> None:
    upload = csv("Day,Sum,Kind\n2026-01-05,1,INTEREST\n2026-01-05,1,INTEREST\n")
    records, _ = parse(mapping.parse_spec(P2P), upload)

    assert len({r.external_id for r in records}) == 2


def test_european_numbers_dates_and_a_symbol_alias() -> None:
    spec = mapping.parse_spec(
        {
            "file": {
                "delimiter": ";",
                "decimal": ",",
                "thousands": " ",
                "date_format": "%d.%m.%Y",
            },
            "columns": {
                "date": "Datum",
                "amount": "Objem",
                "symbol": "Ticker",
                "quantity": "Ks",
                "id": "ID",
            },
            "defaults": {"asset_class": "etf", "type": "BUY", "currency": "CZK"},
        }
    )
    upload = csv("Datum;Objem;Ticker;Ks;ID\n05.01.2026;-1 234,50;OLD;2,5;a1\n")

    records, skipped = parse(spec, upload, symbol_map={"OLD": "NEW.DE"})

    assert skipped == []
    record = records[0]
    assert (record.date, record.amount, record.quantity) == ("2026-01-05", -1234.5, 2.5)
    assert record.asset.identifier == "NEW.DE"
    assert record.currency == "CZK" and record.external_id == "a1"


def test_a_bad_row_is_reported_and_the_rest_land() -> None:
    upload = csv("Day,Sum,Kind\nsoon,1,INTEREST\n2026-01-05,1,INTEREST\n")
    records, skipped = parse(mapping.parse_spec(P2P), upload)

    assert len(records) == 1 and [index for index, _ in skipped] == [0]


@pytest.mark.parametrize(
    "spec",
    [
        {"columns": {"amount": "a"}, "defaults": {"asset_class": "p2p"}},
        {"columns": {"date": "d", "amount": "a"}, "defaults": {"asset_class": "p2p"}},
        {
            "columns": {"date": "d", "amount": "a"},
            "defaults": {"asset_class": "etf", "type": "BUY"},
        },
        {
            "columns": {"date": "d", "amount": "a", "colour": "c"},
            "defaults": {"asset_class": "p2p", "type": "BUY"},
        },
        {
            "columns": {"date": "d", "amount": "a"},
            "defaults": {"asset_class": "gold", "type": "BUY"},
        },
    ],
)
def test_an_unusable_mapping_is_refused(spec: dict) -> None:
    with pytest.raises(mapping.MappingError):
        mapping.parse_spec(spec)


def test_a_connector_with_only_a_mapping_imports_a_workbook(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "my_bank"
    folder.mkdir()
    (folder / "connector.toml").write_text('label = "My bank"\n[import]\n')
    (folder / "mapping.toml").write_text(
        '[columns]\ndate = "Day"\namount = "Sum"\n'
        '[defaults]\nasset_class = "p2p"\ntype = "INTEREST"\n'
    )
    monkeypatch.setenv(connectors.PATH_ENV, str(tmp_path))
    buffer = BytesIO()
    pd.DataFrame({"Day": ["2026-01-05"], "Sum": [1.5]}).to_excel(buffer, index=False)

    report = import_file(conn, buffer.getvalue(), "export.xlsx")

    assert report.detected_format == "my_bank"
    assert (report.inserted, report.errors) == (1, [])
