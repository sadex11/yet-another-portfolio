"""Cell-level coercions shared by every spreadsheet parser."""

import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from yap.core.models import PriceSource
from yap.core.parsers.common import (
    DUPLICATE_REASON,
    ParseError,
    ParseResult,
    is_blank,
    is_dotted_date,
    parse_amount,
    parse_currency,
    parse_date,
    parse_optional_str,
    price_source_for_symbol,
    read_required_frame,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12, 12.0),
        (-3.5, -3.5),
        ("1234.56", 1234.56),
        ("1 234,56", 1234.56),
        ("1,234.56", 1234.56),
        ("1.234,56", 1234.56),
        ("-22", -22.0),
        ("€ -22.00", -22.0),
        ("+0,05", 0.05),
    ],
)
def test_parse_amount_reads_the_exported_number_formats(
    value: object, expected: float
) -> None:
    assert parse_amount(value) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(5), 5.0),
        (np.float64(2.5), 2.5),
        (np.int32(-7), -7.0),
        (np.float32(1.5), 1.5),
    ],
)
def test_parse_amount_reads_numpy_scalars(value: object, expected: float) -> None:
    """pandas hands cells back as numpy scalars, not Python ints and floats."""
    assert parse_amount(value) == pytest.approx(expected)


def test_parse_amount_treats_a_lone_comma_as_the_decimal_separator() -> None:
    """Characterization: ``1,234`` is one and a bit, not one thousand."""
    assert parse_amount("1,234") == pytest.approx(1.234)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        np.bool_(True),
        "",
        "  ",
        "abc",
        float("nan"),
        float("inf"),
        np.float64("nan"),
    ],
)
def test_parse_amount_rejects_what_is_not_a_number(value: object) -> None:
    with pytest.raises(ParseError, match="unparsable amount"):
        parse_amount(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-09-10", "2026-09-10"),
        ("  2026-09-10  ", "2026-09-10"),
        (date(2026, 9, 10), "2026-09-10"),
        (datetime(2026, 9, 10, 7, 3, 36), "2026-09-10"),
        (pd.Timestamp("2026-09-10 07:03:36"), "2026-09-10"),
        ("2026-09-10 00:00:00", "2026-09-10"),
    ],
)
def test_parse_date_returns_iso_days(value: object, expected: str) -> None:
    assert parse_date(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.09.2026", "2026-09-10"),
        ("13.09.2026", "2026-09-13"),
        ("1.2.2026", "2026-02-01"),
        ("  10.09.2026  ", "2026-09-10"),
        # A clock stamp does not make the day ambiguous; it is simply dropped.
        ("10.09.2026 23:30", "2026-09-10"),
        ("10.09.2026 23:30:00", "2026-09-10"),
        ("13.09.2026 01:05", "2026-09-13"),
        ("1.2.2026T09:00", "2026-02-01"),
    ],
)
def test_parse_date_reads_dotted_dates_day_first(value: object, expected: str) -> None:
    """``dd.mm.yyyy`` is Czech/Baltic, never month-first, whatever the day is."""
    assert parse_date(value) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10.09.2026", True),
        ("1.2.2026", True),
        ("10.09.2026 23:30", True),
        ("10.09.2026 23:30:00", True),
        ("10.09.2026 23", False),
        ("2026-09-10", False),
        ("09/10/2026", False),
        ("10. 09. 2026", False),
        ("10.09.26", False),
        ("", False),
    ],
)
def test_is_dotted_date(text: str, expected: bool) -> None:
    """The shape only -- a caller that needs the value calls ``parse_date``."""
    assert is_dotted_date(text) is expected


def test_parse_date_keeps_slashed_dates_month_first() -> None:
    """Slashes stay on the legacy pandas path: US exports are month-first."""
    assert parse_date("09/10/2026") == "2026-09-10"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("02/03/2026 10:15:00", "2026-03-02"),
        ("09/10/2026", "2026-10-09"),
        ("12-03-2026", "2026-03-12"),
        ("31/12/2026", "2026-12-31"),
        # Unambiguous shapes are untouched by the flag.
        ("2026-03-02", "2026-03-02"),
        ("10.09.2026", "2026-09-10"),
    ],
)
def test_parse_date_reads_slashed_dates_day_first_on_request(
    value: str, expected: str
) -> None:
    """``dayfirst=True`` is for European brokers: Broker X's ``02/03`` is 2 March."""
    assert parse_date(value, dayfirst=True) == expected


@pytest.mark.parametrize(
    "value", [None, "", "   ", "not a date", float("nan"), "32.01.2026", "10.13.2026"]
)
def test_parse_date_rejects_what_is_not_a_date(value: object) -> None:
    with pytest.raises(ParseError, match="unparsable date"):
        parse_date(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Lithuania", "Lithuania"),
        ("  CURRENT  ", "CURRENT"),
        (12345678.0, "12345678"),
        (5001, "5001"),
        (1.5, "1.5"),
        ("", None),
        ("   ", None),
        (None, None),
        (float("nan"), None),
        (pd.NaT, None),
    ],
)
def test_parse_optional_str_trims_and_nulls(
    value: object, expected: str | None
) -> None:
    assert parse_optional_str(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        ("", True),
        ("  ", True),
        (float("nan"), True),
        (0, False),
        ("x", False),
        (pd.NaT, True),
    ],
)
def test_is_blank(value: object, expected: bool) -> None:
    assert is_blank(value) is expected


def test_nan_amount_is_not_silently_zero() -> None:
    with pytest.raises(ParseError):
        parse_amount(math.nan)


def test_parse_result_is_generic_and_defaults_to_nothing_skipped() -> None:
    result: ParseResult[str] = ParseResult(records=["a"])

    assert result.records == ["a"]
    assert result.skipped_rows == []


def test_parse_result_carries_the_rows_it_skipped() -> None:
    result: ParseResult[str] = ParseResult(records=[], skipped_rows=[(3, "blank ID")])

    assert result.records == []
    assert result.skipped_rows == [(3, "blank ID")]


def test_duplicate_reason_is_the_agreed_wording() -> None:
    assert DUPLICATE_REASON == "duplicate external_id in file"


def test_read_required_frame_strips_header_whitespace(tmp_path: Path) -> None:
    path = tmp_path / "padded.xlsx"
    pd.DataFrame([{" ID ": "a", "Amount\n": 1}]).to_excel(path, index=False)

    frame = read_required_frame(path, ("ID", "Amount"))

    assert list(frame.columns) == ["ID", "Amount"]
    assert frame.to_dict(orient="records") == [{"ID": "a", "Amount": 1}]


def test_read_required_frame_names_every_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "short.xlsx"
    pd.DataFrame([{"ID": "a"}]).to_excel(path, index=False)

    with pytest.raises(ParseError, match="Missing required columns: Date, Amount"):
        read_required_frame(path, ("ID", "Date", "Amount"))


def test_read_required_frame_turns_an_unreadable_source_into_a_parse_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "not.xlsx"
    path.write_text("this is not a workbook")

    with pytest.raises(ParseError, match="Cannot read workbook"):
        read_required_frame(path, ("ID",))


def test_read_required_frame_selects_the_sheet_it_is_given(tmp_path: Path) -> None:
    path = tmp_path / "sheets.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame([{"ID": "first"}]).to_excel(writer, sheet_name="a", index=False)
        pd.DataFrame([{"ID": "second"}]).to_excel(writer, sheet_name="b", index=False)

    assert read_required_frame(path, ("ID",), sheet=1)["ID"].tolist() == ["second"]
    assert read_required_frame(path, ("ID",), sheet="a")["ID"].tolist() == ["first"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("czk", "CZK"), ("  eur ", "EUR"), ("USD", "USD")],
)
def test_parse_currency_upper_cases_an_iso_code(value: object, expected: str) -> None:
    assert parse_currency(value) == expected


@pytest.mark.parametrize("value", ["Kč", "Kc", "", None, "EURO", "€", 42, "  "])
def test_parse_currency_refuses_a_symbol_or_anything_else(value: object) -> None:
    """``Kč`` upper-cases to ``KČ``, which no FX table will ever have a column for."""
    with pytest.raises(ParseError, match="unparsable currency"):
        parse_currency(value)


def test_price_source_for_symbol_reads_the_exchange_suffix() -> None:
    assert price_source_for_symbol("WRLD.DE") is PriceSource.YFINANCE
    assert price_source_for_symbol("WRLD.DE", isin="XX0000000017") is (
        PriceSource.YFINANCE
    )


def test_a_bare_symbol_is_justetf_only_when_an_isin_comes_with_it() -> None:
    """JustETF is looked up by ISIN, so claiming it without one is a dead end."""
    assert price_source_for_symbol("ABCD", isin="XX0000000090") is PriceSource.JUSTETF
    assert price_source_for_symbol("ABCD") is PriceSource.NONE
    assert price_source_for_symbol("ABCD", isin=None) is PriceSource.NONE
