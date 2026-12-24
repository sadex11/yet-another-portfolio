"""Manual uploads: work out what a statement is, show it, then store it.

This module knows no provider. Each format is a connector (see
:mod:`yap.core.connectors`) with either a ``mapping.toml`` (see
:mod:`yap.core.mapping`) or an ``importer.py`` with two functions:

``detect(upload: Upload) -> bool``
    Whether the file is this provider's. Read the headers, never the file name,
    so that a renamed download still works; only the suffix decides csv versus
    workbook.

``parse(conn, upload: Upload, options: ParseOptions)``
    Returns ``(records, skipped_rows)``: the ledger records and a
    ``(row number, reason)`` pair for each row left out. Raises
    :class:`~yap.core.parsers.common.ParseError` for an unreadable file.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from io import BytesIO
from typing import Any

import pandas as pd

from yap.core import connectors, ledger
from yap.core.config import load_config
from yap.core.models import LedgerRecord
from yap.core.parsers.common import ParseError, is_blank
from yap.core.repositories import transactions

#: A format is the name of the connector that reads it.
Format = str

PREVIEW_COLUMNS: tuple[str, ...] = (
    "date",
    "identifier",
    "type",
    "quantity",
    "amount",
    "currency",
    "external_id",
    "status",
)

#: How deep into a sheet detection looks for a header row. A statement may write
#: a preamble above its table; a file that buries its header deeper than this is
#: reported unrecognised rather than mis-parsed.
_SCAN_ROWS = 40
_WORKBOOK_SUFFIXES = (".xlsx", ".xlsm")
_CSV_SUFFIX = ".csv"


@dataclass(frozen=True)
class Upload:
    """One uploaded file, read once however many connectors look at it."""

    data: bytes
    filename: str

    @property
    def is_csv(self) -> bool:
        return self.filename.lower().endswith(_CSV_SUFFIX)

    @cached_property
    def sheets(self) -> dict[str, list[set[str]]]:
        """Sheet name -> the first rows as sets of cell strings; ``{}`` if unreadable."""
        if not self.filename.lower().endswith(_WORKBOOK_SUFFIXES):
            return {}
        try:
            frames: dict[str, pd.DataFrame] = pd.read_excel(
                BytesIO(self.data),
                header=None,
                nrows=_SCAN_ROWS,
                sheet_name=None,
                dtype=object,
            )
        except Exception:  # noqa: BLE001 - anything unreadable is simply unknown
            return {}
        return {name: _header_rows(frame) for name, frame in frames.items()}

    @cached_property
    def csv_columns(self) -> list[str]:
        """The header of a csv file; empty for anything else."""
        if not self.is_csv:
            return []
        try:
            header = pd.read_csv(BytesIO(self.data), nrows=0, dtype=object).columns
        except Exception:  # noqa: BLE001 - anything unreadable is simply unknown
            return []
        return [str(name) for name in header]

    def has_header(self, columns: Iterable[str]) -> bool:
        """Whether some row of some sheet carries all of ``columns``."""
        wanted = set(columns)
        return any(wanted <= row for rows in self.sheets.values() for row in rows)


@dataclass(frozen=True)
class ParseOptions:
    """What the caller knows that the file does not say."""

    platform: str
    currency: str = "EUR"
    min_date: str | None = None
    symbol_map: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportPreview:
    """What an upload would do, without doing it."""

    detected_format: Format | None
    rows: pd.DataFrame
    parsed: int
    new: int
    duplicates: int
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ImportReport:
    """What an upload did."""

    detected_format: Format | None
    parsed: int
    inserted: int
    skipped: int
    errors: list[str] = field(default_factory=list)


def detect_format(data: bytes, filename: str) -> Format | None:
    """Return the format of ``data``, or ``None`` when nothing matches."""
    upload = Upload(data, filename)
    if not (upload.is_csv or filename.lower().endswith(_WORKBOOK_SUFFIXES)):
        return None
    candidates = sorted(
        connectors.importers().values(),
        key=lambda c: (c.statement_import.priority, c.name),  # type: ignore[union-attr]
    )
    for candidate in candidates:
        if importer_for(candidate).detect(upload):
            return candidate.name
    return None


def importer_for(connector: connectors.Connector) -> Any:
    """``detect`` and ``parse`` of a connector: its Python, else its mapping."""
    from yap.core import mapping

    declared = connector.path / mapping.FILE_NAME
    if declared.is_file() and not (connector.path / "importer.py").is_file():
        return mapping.load(declared)
    return connectors.module(connector, "importer")


def default_platform(fmt: str) -> str:
    """Return the platform asset a format imports into when none is given."""
    return connectors.import_settings(fmt).platform


def preview_import(
    conn: sqlite3.Connection,
    data: bytes,
    filename: str,
    platform_hint: Format | None = None,
    *,
    currency: str = "EUR",
    platform: str | None = None,
    min_date: str | None = None,
    symbol_map: Mapping[str, str] | None = None,
) -> ImportPreview:
    """Parse ``data`` and report what is new, without writing anything.

    ``min_date`` is the inclusive cutoff for the formats that honour one, and
    ``symbol_map`` the caller's ticker aliases.
    """
    detected, records, errors = _parse(
        conn,
        data,
        filename,
        platform_hint,
        currency=currency,
        platform=platform,
        min_date=min_date,
        symbol_map=symbol_map,
    )
    if detected is None:
        return ImportPreview(
            detected_format=None,
            rows=pd.DataFrame(columns=list(PREVIEW_COLUMNS)),
            parsed=0,
            new=0,
            duplicates=0,
            errors=errors,
        )

    platform = platform or default_platform(detected)
    known = transactions.external_ids(conn, _source(detected, platform))
    rows = pd.DataFrame(
        [
            {
                "date": record.date,
                "identifier": record.asset.identifier,
                "type": str(record.type),
                "quantity": record.quantity,
                "amount": record.amount,
                "currency": record.currency,
                "external_id": record.external_id,
                "status": status,
            }
            for record, status in zip(records, _statuses(records, known), strict=True)
        ],
        columns=list(PREVIEW_COLUMNS),
    )
    duplicates = int((rows["status"] == "duplicate").sum()) if not rows.empty else 0
    return ImportPreview(
        detected_format=detected,
        rows=rows,
        parsed=len(records),
        new=len(records) - duplicates,
        duplicates=duplicates,
        errors=errors,
    )


def import_file(
    conn: sqlite3.Connection,
    data: bytes,
    filename: str,
    platform_hint: Format | None = None,
    *,
    currency: str = "EUR",
    platform: str | None = None,
    min_date: str | None = None,
    symbol_map: Mapping[str, str] | None = None,
) -> ImportReport:
    """Parse ``data`` and store whatever is not already known."""
    detected, records, errors = _parse(
        conn,
        data,
        filename,
        platform_hint,
        currency=currency,
        platform=platform,
        min_date=min_date,
        symbol_map=symbol_map,
    )
    if detected is None:
        return ImportReport(None, parsed=0, inserted=0, skipped=0, errors=errors)

    platform = platform or default_platform(detected)
    result = ledger.upsert_records(conn, records, source=_source(detected, platform))
    return ImportReport(
        detected_format=detected,
        parsed=len(records),
        inserted=result.inserted,
        skipped=result.skipped_duplicates + result.duplicate_in_batch,
        errors=errors,
    )


def _parse(
    conn: sqlite3.Connection,
    data: bytes,
    filename: str,
    platform_hint: Format | None,
    *,
    currency: str,
    platform: str | None,
    min_date: str | None,
    symbol_map: Mapping[str, str] | None,
) -> tuple[Format | None, list[LedgerRecord], list[str]]:
    """Detect, parse and map one upload onto ledger records.

    A ``platform_hint`` that disagrees with the headers is a caller error and
    raises. Everything the file itself gets wrong is reported: an upload nothing
    recognises, and a recognised one the parser cannot read -- a statement whose
    header sits under a preamble can look right to detection and still fails
    :func:`~yap.core.parsers.common.read_required_frame`. The preview
    screen must be able to show that, so it never escapes as an exception.
    """
    detected = detect_format(data, filename)
    if platform_hint is not None and detected != platform_hint:
        raise ValueError(
            f"{filename} looks like {detected or 'nothing recognised'}, "
            f"not {platform_hint}"
        )
    if detected is None:
        return None, [], [f"Unrecognised file format: {filename}"]

    options = ParseOptions(
        platform=platform or default_platform(detected),
        currency=currency,
        min_date=min_date,
        symbol_map=(
            load_config().symbol_map(detected) if symbol_map is None else symbol_map
        ),
    )
    importer = importer_for(connectors.importers()[detected])
    try:
        records, skipped = importer.parse(conn, Upload(data, filename), options)
    except ParseError as exc:
        return detected, [], [str(exc)]

    return detected, records, _errors(skipped)


def _errors(skipped: Sequence[tuple[int, str]]) -> list[str]:
    return [f"row {index}: {reason}" for index, reason in skipped]


def _statuses(records: Sequence[LedgerRecord], known: set[str]) -> list[str]:
    """Mark each record ``new`` or ``duplicate``, repeats within the batch too.

    ``ledger.upsert_records`` collapses a repeated ``external_id`` onto its first
    occurrence, so the preview has to as well -- otherwise it would promise more
    rows than the import writes. Statements that repeat a row are where this bites:
    their ids are fingerprints of the economics, so a statement that lists the
    same settlement twice collides with itself by design.
    """
    statuses: list[str] = []
    seen: set[str] = set()
    for record in records:
        already = record.external_id in known or record.external_id in seen
        statuses.append("duplicate" if already else "new")
        seen.add(record.external_id)
    return statuses


def _source(detected: Format, platform: str) -> str:
    return connectors.import_settings(detected).source or platform


def _header_rows(frame: pd.DataFrame) -> list[set[str]]:
    """Return each scanned row of a sheet as a set of trimmed cell strings."""
    return [
        {str(cell).strip() for cell in row if not is_blank(cell)}
        for row in frame.itertuples(index=False, name=None)
    ]
