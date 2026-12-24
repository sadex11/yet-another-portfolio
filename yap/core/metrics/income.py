"""Dividends, interest and adjustments per period.

Income is the third term of the P/L identity, so it is defined here exactly
once: the amount of every ``DIVIDEND``, ``INTEREST`` and ``ADJUSTMENT`` row,
with its own sign.

Amounts are read from a column that is already in the display currency —
:func:`yap.core.metrics.fx_matrix.convert_at_date` converts the ledger
at each row's own date before it gets here, the same contract
:func:`yap.core.metrics.series.cost_basis_series` works to. A currency
with no rate on a payment day therefore raises :class:`MissingFx` upstream,
rather than being counted at the wrong rate or at zero.
"""

from __future__ import annotations

import pandas as pd

from yap.core.models import INCOME_TYPES

#: Period aliases accepted by ``freq``.
FREQUENCIES: dict[str, str] = {"D": "D", "M": "M", "Q": "Q", "Y": "Y"}

#: :data:`~yap.core.models.INCOME_TYPES` as the strings a ``type``
#: column holds, so a caller can narrow a raw frame before converting it.
INCOME_VALUES: tuple[str, ...] = tuple(sorted(item.value for item in INCOME_TYPES))


def income_frame(
    tx: pd.DataFrame,
    *,
    amount_col: str = "amount_display",
    freq: str = "M",
    by: str | None = None,
) -> pd.DataFrame:
    """Return income per period as ``[date, key, income]``, oldest first.

    Each period is labelled with the day it starts — ``2026-03-01`` for March,
    ``2026-01-01`` for Q1 and for 2026 — so a daily, monthly and yearly frame
    all carry the same kind of ``date``. Only periods that were actually paid
    in get a row: a quiet month is absent rather than zero, leaving a caller
    that wants a dense axis to reindex onto its own grid.

    ``by`` names a column of ``tx`` to split on (``asset_class``,
    ``identifier``, …); ``None`` puts everything under one ``"total"`` key.

    Raises:
        ValueError: ``freq`` is not one of :data:`FREQUENCIES`.
    """
    if freq not in FREQUENCIES:
        raise ValueError(
            f"Unsupported frequency {freq!r}; expected one of "
            f"{', '.join(sorted(FREQUENCIES))}"
        )

    income = _income_rows(tx, amount_col)
    if income.empty:
        return _empty()

    period = (
        pd.to_datetime(income["date"]).dt.to_period(FREQUENCIES[freq]).dt.to_timestamp()
    )
    grouped = pd.DataFrame(
        {
            "date": period,
            "key": income[by].astype(str) if by is not None else "total",
            "income": pd.to_numeric(income[amount_col]),
        }
    )
    return (
        grouped.groupby(["date", "key"], as_index=False, sort=True)
        .agg(income=("income", "sum"))
        .reset_index(drop=True)
    )


def income_total(tx: pd.DataFrame, *, amount_col: str = "amount_display") -> float:
    """Return all income earned to date."""
    income = _income_rows(tx, amount_col)
    if income.empty:
        return 0.0
    return float(pd.to_numeric(income[amount_col]).sum())


def _income_rows(tx: pd.DataFrame, amount_col: str) -> pd.DataFrame:
    """Return the ``INCOME_TYPES`` rows of ``tx``, or no rows at all."""
    if tx.empty or not {"type", amount_col} <= set(tx.columns):
        return tx.iloc[0:0]
    return tx[tx["type"].astype(str).isin(INCOME_VALUES)]


def _empty() -> pd.DataFrame:
    """Return the zero-row frame, typed so a caller can chart it unchecked."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "key": pd.Series(dtype="object"),
            "income": pd.Series(dtype="float64"),
        }
    )
