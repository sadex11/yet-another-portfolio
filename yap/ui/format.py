"""String formatting for every number the UI shows. No Streamlit, no colours."""

from __future__ import annotations

import math
from datetime import date, datetime

import pandas as pd

MISSING = "--"


def _is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def money(amount: float | None, ccy: str, *, decimals: int = 2) -> str:
    if _is_missing(amount):
        return MISSING
    assert isinstance(amount, (int, float)) and not math.isnan(amount)
    return f"{ccy} {amount:,.{decimals}f}"


def delta_money(change: float | None, ccy: str) -> str | None:
    if _is_missing(change):
        return None
    assert isinstance(change, (int, float)) and not math.isnan(change)
    return f"{change:+,.2f} {ccy}"


def pct(value: float | None, *, signed: bool = True, decimals: int = 2) -> str:
    if _is_missing(value):
        return MISSING
    assert isinstance(value, (int, float)) and not math.isnan(value)
    template = f"{{:+.{decimals}f}} %" if signed else f"{{:.{decimals}f}} %"
    return template.format(value)


def ratio_pct(value: float | None, *, signed: bool = True, decimals: int = 2) -> str:
    """Render a fraction as a percentage.

    core.metrics returns ratios (positions.pnl_pct, Delta.pct) as fractions;
    this is the only place the UI multiplies one by 100 outside a *_view frame.
    """
    if _is_missing(value):
        return MISSING
    assert isinstance(value, (int, float)) and not math.isnan(value)
    return pct(
        abs(value) * 100.0 if not signed else value * 100.0,
        signed=signed,
        decimals=decimals,
    )


def qty(value: float | None) -> str:
    if _is_missing(value):
        return MISSING
    assert isinstance(value, (int, float)) and not math.isnan(value)
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text or "0"


def days_to(due: date | str | None, today: date) -> int | None:
    if due is None:
        return None
    if isinstance(due, str):
        due = datetime.strptime(due, "%Y-%m-%d").date()
    return (due - today).days


def label_with_ticker(name: str | None, identifier: str) -> str:
    clean = (name or "").strip()
    if not clean or clean.upper() == identifier.upper():
        return identifier
    return f"{clean} ({identifier})"


def plain(text: object) -> str:
    """``text`` from a file or a provider, safe to show where Markdown is read.

    Without ``[`` there is no link and no image, which would load from the
    address the text names.
    """
    return str(text).replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def native_ccy(tx: pd.DataFrame, fallback: str) -> str:
    """The one currency a transactions frame is denominated in, else `fallback`.

    read_api.transactions returns `amount` unconverted, so a panel that charts
    those amounts has to say which currency they are in. When a frame mixes
    currencies there is no honest single label, and the caller's display
    currency is used as a neutral fallback.
    """
    if tx.empty or "currency" not in tx.columns:
        return fallback
    found = {str(value) for value in tx["currency"].dropna()}
    return found.pop() if len(found) == 1 else fallback
