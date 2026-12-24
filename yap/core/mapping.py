"""Declarative importer: a connector with ``mapping.toml`` needs no Python.

::

    [file]                      # all optional
    sheet = "Transactions"      # default: the first sheet holding the columns
    delimiter = ";"             # csv only, default ","
    encoding = "utf-8-sig"
    decimal = ","               # default "."
    thousands = " "
    date_format = "%d.%m.%Y"    # default: recognised automatically
    dayfirst = true             # for 02/03/2026 meaning 2 March

    [columns]                   # field = "header in the file"
    date = "Date"               # required
    amount = "Amount"           # required
    type = "Type"
    currency = "Currency"
    id = "Transaction ID"
    symbol = "Ticker"
    isin = "ISIN"
    name = "Name"
    quantity = "Quantity"
    price = "Price"

    [defaults]
    asset_class = "p2p"         # required: etf stock crypto bond fund p2p
    currency = "EUR"
    type = "INTEREST"           # when there is no type column

    [types]                     # the file's word = BUY, SELL, DIVIDEND, ...
    "Repayment" = "PRINCIPAL_REPAYMENT"

P2P rows land on the platform's asset. Other classes need ``symbol``, ``isin``
or ``name`` to say which asset a row belongs to. A type the table does not
name becomes ``UNKNOWN``, which no metric counts.
"""

from __future__ import annotations

import csv
import sqlite3
import tomllib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from yap.core import imports
from yap.core.models import (
    AssetClass,
    LedgerRecord,
    NewAsset,
    TxType,
    fingerprint,
)
from yap.core.parsers.common import (
    ParseError,
    is_blank,
    parse_amount,
    parse_currency,
    parse_date,
)
from yap.core.sources.prices.registry import default_price_source_kind

FILE_NAME = "mapping.toml"
FIELDS = (
    "date",
    "amount",
    "type",
    "currency",
    "id",
    "symbol",
    "isin",
    "name",
    "quantity",
    "price",
)
_HEADER_SCAN = 40


class MappingError(ValueError):
    """``mapping.toml`` cannot be used."""


@dataclass(frozen=True)
class Mapping_:
    columns: Mapping[str, str]
    asset_class: AssetClass
    types: Mapping[str, TxType] = field(default_factory=dict)
    default_type: TxType | None = None
    default_currency: str = "EUR"
    sheet: str | None = None
    delimiter: str = ","
    encoding: str = "utf-8-sig"
    decimal: str = "."
    thousands: str = ""
    date_format: str | None = None
    dayfirst: bool = False

    # -------------------------------------------------------------- reading

    def table(self, upload: imports.Upload) -> pd.DataFrame | None:
        """The rows under the header holding every mapped column, or ``None``."""
        wanted = set(self.columns.values())
        for frame in self._frames(upload):
            for index in range(min(len(frame), _HEADER_SCAN)):
                header = [str(cell).strip() for cell in frame.iloc[index]]
                if wanted <= set(header):
                    table = frame.iloc[index + 1 :].copy()
                    table.columns = header
                    # Blank and repeated headers: the first of a name counts.
                    return table.loc[:, ~table.columns.duplicated()]
        return None

    def _frames(self, upload: imports.Upload) -> list[pd.DataFrame]:
        try:
            if upload.is_csv:
                # A preamble has fewer cells than the table under it, which
                # pandas' csv reader refuses and this does not.
                text = upload.data.decode(self.encoding)
                rows = csv.reader(StringIO(text), delimiter=self.delimiter)
                return [pd.DataFrame(list(rows), dtype=object)]
            sheets = pd.read_excel(
                BytesIO(upload.data), sheet_name=None, header=None, dtype=object
            )
        except Exception:  # noqa: BLE001 - anything unreadable is simply unknown
            return []
        if self.sheet is not None:
            return [sheets[self.sheet]] if self.sheet in sheets else []
        return list(sheets.values())

    # -------------------------------------------------- the importer protocol

    def detect(self, upload: imports.Upload) -> bool:
        return self.table(upload) is not None

    def parse(
        self,
        conn: sqlite3.Connection,
        upload: imports.Upload,
        options: imports.ParseOptions,
    ) -> tuple[list[LedgerRecord], list[tuple[int, str]]]:
        table = self.table(upload)
        if table is None:
            raise ParseError(
                f"no header row with the columns {', '.join(self.columns.values())}"
            )
        records: list[LedgerRecord] = []
        skipped: list[tuple[int, str]] = []
        seen: Counter[str] = Counter()
        for index, row in enumerate(table.to_dict(orient="records")):
            cells = {key: row.get(column) for key, column in self.columns.items()}
            if all(is_blank(value) or value == "" for value in cells.values()):
                continue
            try:
                record = self._record(cells, options)
            except (ParseError, ValueError) as exc:
                skipped.append((index, str(exc)))
                continue
            if options.min_date and record.date < options.min_date:
                continue
            if "id" not in self.columns:
                # Two identical rows are two payments: number the repeats.
                seen[record.external_id] += 1
                if seen[record.external_id] > 1:
                    record = replace(
                        record,
                        external_id=f"{record.external_id}:{seen[record.external_id]}",
                    )
            records.append(record)
        return records, skipped

    def _record(
        self, cells: Mapping[str, Any], options: imports.ParseOptions
    ) -> LedgerRecord:
        def text(key: str) -> str | None:
            value = cells.get(key)
            if value is None or is_blank(value) or str(value).strip() == "":
                return None
            return str(value).strip()

        def number(key: str) -> float | None:
            value = cells.get(key)
            if text(key) is None:
                return None
            if isinstance(value, int | float):
                return float(value)
            raw = str(value).strip()
            if self.thousands:
                raw = raw.replace(self.thousands, "")
            if self.decimal != ".":
                raw = raw.replace(self.decimal, ".")
            return parse_amount(raw)

        when = cells.get("date")
        if self.date_format and isinstance(when, str):
            day = datetime.strptime(when.strip(), self.date_format).date().isoformat()
        else:
            day = parse_date(when, dayfirst=self.dayfirst)
        amount = number("amount")
        if amount is None:
            raise ParseError("blank amount")

        word = text("type")
        if word is None:
            if self.default_type is None:
                raise ParseError("blank type")
            kind = self.default_type
        else:
            kind = self.types.get(word.upper(), TxType.UNKNOWN)

        currency = parse_currency(text("currency") or self.default_currency)
        symbol, isin, name = text("symbol"), text("isin"), text("name")
        if symbol:
            symbol = options.symbol_map.get(symbol, symbol)
        if self.asset_class is AssetClass.P2P:
            identifier = options.platform
        else:
            identifier = symbol or isin or name or ""
        if not identifier:
            raise ParseError("no symbol, ISIN or name to identify the asset")
        asset = NewAsset(
            asset_class=self.asset_class,
            identifier=identifier,
            currency=currency,
            isin=None if self.asset_class is AssetClass.P2P else isin,
            name=name or identifier,
        )
        asset = replace(asset, price_source=default_price_source_kind(asset))
        quantity = number("quantity")
        external_id = text("id") or fingerprint(
            day, kind, identifier, quantity, amount, currency
        )
        if self.asset_class is AssetClass.P2P:
            external_id = f"{options.platform}:{external_id}"
        return LedgerRecord(
            asset=asset,
            date=day,
            type=kind,
            amount=amount,
            currency=currency,
            external_id=external_id,
            quantity=quantity,
            price=number("price"),
        )


def parse_spec(data: Mapping[str, Any]) -> Mapping_:
    """A checked mapping from the parsed TOML."""
    columns = data.get("columns", {})
    defaults = data.get("defaults", {})
    options = data.get("file", {})
    unknown = set(columns) - set(FIELDS)
    if unknown:
        raise MappingError(f"unknown columns: {', '.join(sorted(unknown))}")
    for key in ("date", "amount"):
        if not columns.get(key):
            raise MappingError(f"[columns] {key} is required")
    try:
        asset_class = AssetClass(defaults.get("asset_class", ""))
        types = {
            str(word).upper(): TxType(kind)
            for word, kind in data.get("types", {}).items()
        }
        default_type = TxType(defaults["type"]) if "type" in defaults else None
    except ValueError as exc:
        raise MappingError(str(exc)) from exc
    if "type" not in columns and default_type is None:
        raise MappingError("name a type column or [defaults] type")
    if asset_class is not AssetClass.P2P and not (
        {"symbol", "isin", "name"} & set(columns)
    ):
        raise MappingError("name a symbol, isin or name column")
    if "type" in columns:
        # A file that already uses the canonical words needs no [types] table.
        types = {**{str(item): item for item in TxType}, **types}
    return Mapping_(
        columns=dict(columns),
        asset_class=asset_class,
        types=types,
        default_type=default_type,
        default_currency=defaults.get("currency", "EUR"),
        sheet=options.get("sheet"),
        delimiter=options.get("delimiter", ","),
        encoding=options.get("encoding", "utf-8-sig"),
        decimal=options.get("decimal", "."),
        thousands=options.get("thousands", ""),
        date_format=options.get("date_format"),
        dayfirst=bool(options.get("dayfirst", False)),
    )


def load(path: Path) -> Mapping_:
    try:
        return parse_spec(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MappingError(f"cannot read {path}: {exc}") from exc
