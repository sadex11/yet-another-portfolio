from __future__ import annotations

from datetime import date

from yap.ui import format as fmt


def test_money_groups_and_keeps_two_decimals() -> None:
    assert fmt.money(1234.5, "CZK") == "CZK 1,234.50"
    assert fmt.money(-42.0, "EUR") == "EUR -42.00"


def test_money_handles_missing_values() -> None:
    assert fmt.money(None, "CZK") == "--"
    assert fmt.money(float("nan"), "CZK") == "--"


def test_delta_money_is_signed_or_none() -> None:
    assert fmt.delta_money(120.0, "USD") == "+120.00 USD"
    assert fmt.delta_money(-120.0, "USD") == "-120.00 USD"
    assert fmt.delta_money(None, "USD") is None


def test_pct() -> None:
    assert fmt.pct(3.2134) == "+3.21 %"
    assert fmt.pct(-3.2134) == "-3.21 %"
    assert fmt.pct(3.2134, signed=False) == "3.21 %"
    assert fmt.pct(None) == "--"


def test_ratio_pct_scales_core_fractions() -> None:
    """core returns positions.pnl_pct and Delta.pct as fractions."""
    assert fmt.ratio_pct(0.032134) == "+3.21 %"
    assert fmt.ratio_pct(-0.5, signed=False) == "50.00 %"
    assert fmt.ratio_pct(None) == "--"
    assert fmt.ratio_pct(float("nan")) == "--"


def test_qty_drops_trailing_zeros() -> None:
    assert fmt.qty(42.0) == "42"
    assert fmt.qty(0.15) == "0.15"
    assert fmt.qty(None) == "--"


def test_days_to_accepts_dates_and_strings() -> None:
    assert fmt.days_to(date(2026, 9, 20), date(2026, 9, 10)) == 10
    assert fmt.days_to("2026-09-01", date(2026, 9, 10)) == -9
    assert fmt.days_to(None, date(2026, 9, 10)) is None


def test_label_with_ticker() -> None:
    assert fmt.label_with_ticker("Microsoft", "MSFT") == "Microsoft (MSFT)"
    assert fmt.label_with_ticker(None, "MSFT") == "MSFT"
    assert fmt.label_with_ticker("MSFT", "MSFT") == "MSFT"


def test_native_ccy_reports_a_single_currency_only() -> None:
    import pandas as pd

    assert fmt.native_ccy(pd.DataFrame({"currency": ["EUR", "EUR"]}), "CZK") == "EUR"
    assert fmt.native_ccy(pd.DataFrame({"currency": ["EUR", "USD"]}), "CZK") == "CZK"
    assert fmt.native_ccy(pd.DataFrame(), "CZK") == "CZK"
