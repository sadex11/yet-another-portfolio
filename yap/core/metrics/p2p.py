"""Portfolio semantics for peer-to-peer lending.

Ported from ``structure/utils/p2p_metrics.py``. The input is now the unified
transactions frame, so categories come from :class:`TxType` instead of string
suffixes, and the platform's own fields (loan id, country, status, its raw
type name) are unpacked from the ``extra`` JSON column.

For P2P, ``net_invested`` means outstanding principal and "idle cash" is the
sum of every amount -- money sitting on the platform, not invested anywhere.

Every function takes the frame as :func:`yap.core.repositories.
transactions.fetch` returns it (``date``, ``type``, ``extra`` plus the money
column named by ``amount_col``, e.g. ``"amount"`` or ``"amount_display"``),
tolerates missing optional columns, and returns an empty frame or ``0.0`` for
empty input.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from enum import StrEnum

import pandas as pd

from yap.core.models import TxType

#: Fields the P2P ledger keeps inside ``transactions.extra``.
EXTRA_FIELDS: tuple[str, ...] = ("raw_type", "loan_id", "country", "loan_status")

DIMENSIONS: tuple[str, ...] = ("country", "loan_status")
#: Status the platform gives a loan that is still running.
ACTIVE_LOAN_STATUS = "CURRENT"
#: Below this a loan's outstanding principal is float dust, not a running loan.
_PRINCIPAL_EPSILON = 1e-6


class TxCategory(StrEnum):
    """Portfolio meaning of a transaction inside a P2P account."""

    INVESTMENT = "INVESTMENT"
    PRINCIPAL_IN = "PRINCIPAL_IN"
    INCOME = "INCOME"
    CASH = "CASH"
    UNKNOWN = "UNKNOWN"


#: ``FEE`` maps to :attr:`TxCategory.INCOME` here and nowhere else in the app:
#: a P2P "fee" is a late-payment penalty the borrower pays *to* the lender, not
#: a commission. The mapping is unreachable through the ledger in any case --
#: :func:`yap.core.ledger.map_p2p_type` turns every ``*_FEE`` row into
#: ``INTEREST`` -- so it stands only for a frame handed in by hand. Portfolio
#: cost basis is the other reading, and it lives in
#: :data:`yap.core.models.INVESTED_TYPES`.
CATEGORIES: dict[TxType, TxCategory] = {
    TxType.BUY: TxCategory.INVESTMENT,
    TxType.SELL: TxCategory.PRINCIPAL_IN,
    TxType.PRINCIPAL_REPAYMENT: TxCategory.PRINCIPAL_IN,
    TxType.INTEREST: TxCategory.INCOME,
    TxType.DIVIDEND: TxCategory.INCOME,
    TxType.ADJUSTMENT: TxCategory.INCOME,
    TxType.FEE: TxCategory.INCOME,
    TxType.DEPOSIT: TxCategory.CASH,
    TxType.WITHDRAWAL: TxCategory.CASH,
    TxType.UNKNOWN: TxCategory.UNKNOWN,
}

_NORMALIZED_DTYPES: dict[str, str] = {
    "date": "datetime64[ns]",
    "tx_type": "object",
    "value": "float64",
    "category": "object",
    **{field: "object" for field in EXTRA_FIELDS},
}


def expand_extra(tx: pd.DataFrame) -> pd.DataFrame:
    """Return ``tx`` with the four ``extra`` fields as real columns.

    A missing, null or unparsable ``extra`` leaves every field ``None``, so a
    frame that never went through the P2P ledger still normalises.
    """
    expanded = tx.copy()
    parsed = [_extra(value) for value in tx.get("extra", pd.Series(dtype=object))]
    for field in EXTRA_FIELDS:
        expanded[field] = [item.get(field) for item in parsed] if parsed else None
    return expanded


def categorize(tx_type: str) -> TxCategory:
    """Map a transaction type onto its P2P category.

    Anything outside :class:`TxType` falls back to
    :attr:`TxCategory.UNKNOWN`, so a type the ledger has not learned yet never
    silently distorts outstanding principal or earnings.
    """
    try:
        return CATEGORIES[TxType(str(tx_type).strip().upper())]
    except ValueError:
        return TxCategory.UNKNOWN


def normalize(tx: pd.DataFrame, amount_col: str = "amount") -> pd.DataFrame:
    """Return the canonical frame every other metric in this module builds on.

    Columns: ``date`` (datetime, truncated to the day), ``tx_type`` (trimmed
    and upper-cased), ``value`` (float), ``category`` (the string value of
    :class:`TxCategory`), plus the four :data:`EXTRA_FIELDS`. Rows are sorted
    by date.

    Dates are parsed per value, so an export mixing ``YYYY-MM-DD`` with full
    timestamps is fine; anything unparsable becomes ``NaT``. Such rows survive
    here and in :func:`idle_cash`, but no dated series can place them.
    """
    if tx.empty or not {"date", "type", amount_col} <= set(tx.columns):
        return _empty_frame(_NORMALIZED_DTYPES)

    expanded = expand_extra(tx)
    tx_type = expanded["type"].map(_as_key)
    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(
                expanded["date"], format="mixed", errors="coerce"
            ).dt.normalize(),
            "tx_type": tx_type,
            "value": pd.to_numeric(expanded[amount_col], errors="coerce").fillna(0.0),
            "category": tx_type.map(lambda key: categorize(key).value),
            **{field: expanded[field] for field in EXTRA_FIELDS},
        }
    )
    normalized["value"] = normalized["value"].astype(float)
    return normalized.sort_values("date", kind="stable").reset_index(drop=True)


def unknown_types(tx: pd.DataFrame, amount_col: str = "amount") -> list[str]:
    """Return the platform type names nothing recognises, sorted.

    The platform's own name is reported, not the unified ``UNKNOWN``; a row
    with no raw type has no name to report and is left out.
    """
    normalized = normalize(tx, amount_col)
    unknown = normalized.loc[
        normalized["category"] == TxCategory.UNKNOWN.value, "raw_type"
    ]
    return sorted({_as_key(name) for name in unknown if _as_key(name)})


def outstanding_principal_history(
    tx: pd.DataFrame, amount_col: str = "amount"
) -> pd.DataFrame:
    """Return the daily cumulative outstanding principal (``date``/``outstanding``)."""
    normalized = normalize(tx, amount_col)
    daily = _daily_sum(normalized, _principal_delta(normalized), _is_principal)
    if daily.empty:
        return _empty_frame({"date": "datetime64[ns]", "outstanding": "float64"})
    return pd.DataFrame(
        {"date": daily["date"], "outstanding": daily["total"].cumsum().clip(lower=0.0)}
    )


def outstanding_principal(tx: pd.DataFrame, amount_col: str = "amount") -> float:
    """Return the money currently lent out: invested minus principal repaid."""
    return _last_value(outstanding_principal_history(tx, amount_col), "outstanding")


def earnings_history(tx: pd.DataFrame, amount_col: str = "amount") -> pd.DataFrame:
    """Return the daily cumulative profit/loss (``date``/``profit_loss``)."""
    normalized = normalize(tx, amount_col)
    daily = _daily_sum(normalized, _income_value(normalized), _is_income)
    if daily.empty:
        return _empty_frame({"date": "datetime64[ns]", "profit_loss": "float64"})
    return pd.DataFrame({"date": daily["date"], "profit_loss": daily["total"].cumsum()})


def total_earnings(tx: pd.DataFrame, amount_col: str = "amount") -> float:
    """Return interest, fees and purchase differences earned to date."""
    return _last_value(earnings_history(tx, amount_col), "profit_loss")


def monthly_earnings(tx: pd.DataFrame, amount_col: str = "amount") -> pd.DataFrame:
    """Return earnings per calendar month (``month`` at month start/``earnings``)."""
    normalized = normalize(tx, amount_col)
    income = pd.DataFrame(
        {
            "month": normalized["date"].dt.to_period("M").dt.to_timestamp(),
            "earnings": _income_value(normalized),
        }
    )
    income = income[_is_income(normalized) & normalized["date"].notna()]
    if income.empty:
        return _empty_frame({"month": "datetime64[ns]", "earnings": "float64"})
    return income.groupby("month", as_index=False, sort=True).agg(
        earnings=("earnings", "sum")
    )


def idle_cash(tx: pd.DataFrame, amount_col: str = "amount") -> float:
    """Return the platform cash balance: the sum of every transaction amount."""
    return float(normalize(tx, amount_col)["value"].sum())


def active_loans(tx: pd.DataFrame, amount_col: str = "amount") -> int:
    """Return how many distinct loans are still running.

    A loan counts once, however many transactions it has. It is running when a
    row carries the status :data:`ACTIVE_LOAN_STATUS`, or -- for a platform
    that exports no status at all, one platform -- when no row of the loan has one
    and its principal is still outstanding (invested more than repaid).
    Other platforms' loans always carry a status, so that second rule never touches
    them.
    """
    normalized = normalize(tx, amount_col)
    loans = normalized[normalized["loan_id"].notna()].assign(
        status=lambda frame: frame["loan_status"].map(_as_key),
        delta=_principal_delta(normalized),
    )
    if loans.empty:
        return 0
    per_loan = loans.groupby("loan_id").agg(
        current=("status", lambda s: bool((s == ACTIVE_LOAN_STATUS).any())),
        has_status=("status", lambda s: bool((s != "").any())),
        outstanding=("delta", "sum"),
    )
    running = per_loan["current"] | (
        ~per_loan["has_status"] & (per_loan["outstanding"] > _PRINCIPAL_EPSILON)
    )
    return int(running.sum())


def breakdown(
    tx: pd.DataFrame, dimension: str, amount_col: str = "amount"
) -> pd.DataFrame:
    """Split loan-level outstanding, earnings and loan counts by ``dimension``.

    The first column is named after ``dimension``. Only rows tied to a loan
    take part; cash movements such as deposits have no country or status and
    would otherwise form a meaningless group.

    Raises:
        ValueError: ``dimension`` is not one of :data:`DIMENSIONS`.
    """
    if dimension not in DIMENSIONS:
        raise ValueError(
            f"Unsupported breakdown dimension {dimension!r}; "
            f"expected one of {', '.join(DIMENSIONS)}"
        )

    normalized = normalize(tx, amount_col)
    loans = normalized.assign(
        delta=_principal_delta(normalized), earnings=_income_value(normalized)
    )
    loans = loans[loans["loan_id"].notna() & loans[dimension].notna()]
    if loans.empty:
        return _empty_frame(
            {
                dimension: "object",
                "outstanding": "float64",
                "earnings": "float64",
                "loans": "int64",
            }
        )

    grouped = loans.groupby(dimension, as_index=False, sort=True).agg(
        outstanding=("delta", "sum"),
        earnings=("earnings", "sum"),
        loans=("loan_id", "nunique"),
    )
    grouped["outstanding"] = grouped["outstanding"].clip(lower=0.0)
    return grouped.reset_index(drop=True)


def _extra(value: object) -> dict[str, object]:
    """Return one ``extra`` cell as a mapping; anything odd becomes ``{}``."""
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_key(value: object) -> str:
    """Return a type or status in its canonical trimmed, upper-cased form."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().upper()


def _principal_delta(normalized: pd.DataFrame) -> pd.Series:
    """Return the per-row change in outstanding principal.

    Investments increase it and principal coming back reduces it, whichever
    sign the platform happens to export the amount with.
    """
    magnitude = normalized["value"].abs()
    category = normalized["category"]
    delta = pd.Series(0.0, index=normalized.index, dtype=float)
    delta = delta.mask(category == TxCategory.INVESTMENT.value, magnitude)
    return delta.mask(category == TxCategory.PRINCIPAL_IN.value, -magnitude)


def _income_value(normalized: pd.DataFrame) -> pd.Series:
    """Return the per-row signed profit/loss, zero for non-income rows."""
    return normalized["value"].where(
        normalized["category"] == TxCategory.INCOME.value, 0.0
    )


def _is_principal(normalized: pd.DataFrame) -> pd.Series:
    """Return a mask of the rows that move outstanding principal."""
    return normalized["category"].isin(
        [TxCategory.INVESTMENT.value, TxCategory.PRINCIPAL_IN.value]
    )


def _is_income(normalized: pd.DataFrame) -> pd.Series:
    """Return a mask of the rows that contribute profit or loss."""
    return normalized["category"] == TxCategory.INCOME.value


def _daily_sum(
    normalized: pd.DataFrame,
    values: pd.Series,
    mask: Callable[[pd.DataFrame], pd.Series],
) -> pd.DataFrame:
    """Collapse ``values`` to one ``date``/``total`` row per day, oldest first.

    Only the rows selected by ``mask`` take part, so a day whose only relevant
    transaction happens to be worth zero still yields a point on the curve.
    """
    frame = pd.DataFrame({"date": normalized["date"], "total": values})
    frame = frame[mask(normalized) & normalized["date"].notna()]
    if frame.empty:
        return _empty_frame({"date": "datetime64[ns]", "total": "float64"})
    return frame.groupby("date", as_index=False, sort=True).agg(total=("total", "sum"))


def _last_value(history: pd.DataFrame, column: str) -> float:
    """Return the final point of a cumulative history, or ``0.0`` when empty."""
    if history.empty:
        return 0.0
    return float(history[column].iloc[-1])


def _empty_frame(dtypes: dict[str, str]) -> pd.DataFrame:
    """Build a row-less frame with the given columns and dtypes."""
    return pd.DataFrame(
        {column: pd.Series(dtype=dtype) for column, dtype in dtypes.items()}
    )
