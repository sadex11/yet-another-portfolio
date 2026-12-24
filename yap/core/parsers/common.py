"""Cell-level coercions shared by every parser.

Lifted unchanged from the P2P xlsx importer: exports really do mix locales,
so a "number" may arrive as ``1 234,56`` and a "date" as a pandas Timestamp.
Anything unusable raises :class:`ParseError` and the caller records the row as
skipped rather than guessing.

Two behaviours diverge from that importer, because seven parsers now share
this module: ``dd.mm.yyyy`` is read day-first instead of being handed to
pandas' per-value order inference, and numpy scalars are accepted as numbers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import IO, Generic, TypeVar

import numpy as np
import pandas as pd

from yap.core.models import PriceSource

T = TypeVar("T")

#: ``skipped_rows`` reason for a row collapsed as an in-file duplicate.
DUPLICATE_REASON = "duplicate external_id in file"

_ALLOWED_AMOUNT_CHARS = frozenset("0123456789-+.,")

#: ``dd.mm.yyyy``, optionally followed by a clock time — Czech and Baltic
#: exports write dates dot-separated and day-first, so they must never reach
#: pandas' per-value order inference. Some exports stamp the same shape with a time
#: (``10.09.2026 23:30``), and only the day is kept.
_DOTTED_DATE = re.compile(
    r"^(?P<day>\d{1,2}\.\d{1,2}\.\d{4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"
)

#: An ISO 4217 code, once the cell has been trimmed and upper-cased.
_CURRENCY_CODE = re.compile(r"^[A-Z]{3}$")


class ParseError(ValueError):
    """Raised when a value or a whole document cannot be parsed."""


@dataclass(frozen=True)
class ParseResult(Generic[T]):
    """Rows that parsed, plus ``(row index, reason)`` for the ones that did not."""

    records: list[T]
    skipped_rows: list[tuple[int, str]] = field(default_factory=list)


def read_required_frame(
    source: str | Path | IO[bytes],
    required: Sequence[str],
    *,
    sheet: int | str = 0,
) -> pd.DataFrame:
    """Read one sheet as raw cells, once it is known to carry ``required``.

    Cells stay ``object``-typed so the coercions above see what was exported,
    header whitespace is stripped, and either failure -- an unreadable source
    or a missing column -- is a document-level :class:`ParseError`.
    """
    try:
        frame = pd.read_excel(source, sheet_name=sheet, dtype=object).rename(
            columns=lambda name: str(name).strip()
        )
    except Exception as exc:  # noqa: BLE001 - any openpyxl failure is a parse error
        raise ParseError(f"Cannot read workbook: {exc}") from exc

    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ParseError(f"Missing required columns: {', '.join(missing)}")
    return frame


def parse_amount(value: object) -> float:
    """Return ``value`` as a signed float, tolerating exported number formats."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ParseError(f"unparsable amount: {value!r}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            raise ParseError(f"unparsable amount: {value!r}")
        return number
    if isinstance(value, str):
        cleaned = "".join(char for char in value if char in _ALLOWED_AMOUNT_CHARS)
        if "," in cleaned and "." in cleaned:
            decimal_separator = "," if cleaned.rfind(",") > cleaned.rfind(".") else "."
            cleaned = cleaned.replace(
                "," if decimal_separator == "." else ".", ""
            ).replace(decimal_separator, ".")
        elif "," in cleaned:
            cleaned = cleaned.replace(",", ".")
        if not cleaned:
            raise ParseError(f"unparsable amount: {value!r}")
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ParseError(f"unparsable amount: {value!r}") from exc
    raise ParseError(f"unparsable amount: {value!r}")


def parse_optional_str(value: object) -> str | None:
    """Return ``value`` as a trimmed string, or ``None`` when it is blank."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    return text or None


def is_dotted_date(text: str) -> bool:
    """Return whether ``text`` is a ``dd.mm.yyyy`` date, with or without a time.

    A caller that must accept *only* the Czech/Baltic dotted shape -- rejecting
    an ISO or slashed date rather than guessing at it -- asks this first and
    then hands the text to :func:`parse_date`. ``10.09.2026 23:30`` and
    ``10.09.2026 23:30:00`` count: the clock does not make the day ambiguous.
    """
    return bool(_DOTTED_DATE.match(text))


def parse_currency(value: object) -> str:
    """Return ``value`` as an ISO 4217 code, upper-cased.

    A currency cell is either a code or a mistake. The Czech ``Kč`` is a
    *symbol*, and upper-casing it yields ``KČ``, which would go on to name an
    asset's currency and an FX column that can never be resolved -- so it is
    refused here, where the row can still be skipped with a reason.

    Raises:
        ParseError: the cell is blank, or is not three letters.
    """
    text = parse_optional_str(value)
    if text is None:
        raise ParseError(f"unparsable currency: {value!r}")
    code = text.upper()
    if not _CURRENCY_CODE.match(code):
        raise ParseError(f"unparsable currency: {value!r}")
    return code


def parse_date(value: object, *, dayfirst: bool = False) -> str:
    """Return ``value`` as an ISO ``YYYY-MM-DD`` date string.

    Dotted ``dd.mm.yyyy`` strings are always day-first, with or without a
    trailing clock time (``10.09.2026 23:30``, ``10.09.2026 23:30:00``), which
    is dropped. Every other string is month-first by default, so ``09/10/2026``
    stays 10 September. Pass ``dayfirst=True`` for a source that stamps slashed
    or dashed dates the European way round -- a Czech broker's ``02/03/2026`` is 2 March
    -- which reads those day-first and leaves unambiguous shapes (ISO, month
    names) alone.
    """
    if value is None or value is pd.NaT:
        raise ParseError(f"unparsable date: {value!r}")
    if isinstance(value, float) and math.isnan(value):
        raise ParseError(f"unparsable date: {value!r}")
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ParseError(f"unparsable date: {value!r}")
        dotted = _DOTTED_DATE.match(text)
        if dotted is not None:
            try:
                return datetime.strptime(dotted.group("day"), "%d.%m.%Y").strftime(
                    "%Y-%m-%d"
                )
            except ValueError as exc:
                raise ParseError(f"unparsable date: {value!r}") from exc
        try:
            timestamp = pd.to_datetime(text, format="mixed", dayfirst=dayfirst)
        except (ValueError, TypeError) as exc:
            raise ParseError(f"unparsable date: {value!r}") from exc
        if timestamp is pd.NaT:
            raise ParseError(f"unparsable date: {value!r}")
        return timestamp.strftime("%Y-%m-%d")
    raise ParseError(f"unparsable date: {value!r}")


def price_source_for_symbol(symbol: str, *, isin: str | None = None) -> PriceSource:
    """Return the price adapter a ticker implies.

    A symbol carrying an exchange suffix (``WRLD.DE``) is quoted by yfinance.
    A bare short code is a JustETF alias **only when an ISIN came with it**:
    JustETF is looked up by ISIN, so claiming that source without one would
    register an asset the price job can never fetch. Some statements have no
    ISIN column, so its bare symbols land on :attr:`PriceSource.NONE` and the
    price registry — or a later enrichment that finds the ISIN — decides.
    """
    if "." in symbol:
        return PriceSource.YFINANCE
    return PriceSource.JUSTETF if isin else PriceSource.NONE


def is_blank(value: object) -> bool:
    """Return whether a spreadsheet cell holds nothing at all."""
    if value is None or value is pd.NaT:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()
