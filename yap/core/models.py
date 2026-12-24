"""Domain vocabulary shared by every ``yap.core`` module.

This module is the single source of truth for the sign convention:
``transactions.amount`` is the signed cash effect on the investor, expressed in
``currency``, and ``transactions.quantity`` the signed change in units held.
:func:`normalize_amount` and :func:`normalize_quantity` are the only places that
decide a sign; the database CHECK constraints in ``core/db/schema.py`` mirror
them.

The P/L identity every metric holds to is ``pnl = value - net_invested +
income_cum``, with ``net_invested = -sum(amount)`` over :data:`INVESTED_TYPES`
and ``income_cum = sum(amount)`` over :data:`INCOME_TYPES`. Those two sets are
the whole definition, so a type that moves the cost basis is added there and
nowhere else.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd


class AssetClass(StrEnum):
    """The six asset classes the schema accepts."""

    ETF = "etf"
    STOCK = "stock"
    CRYPTO = "crypto"
    BOND = "bond"
    FUND = "fund"
    P2P = "p2p"


class TxType(StrEnum):
    """Portfolio meaning of a transaction, independent of the source platform."""

    BUY = "BUY"
    SELL = "SELL"
    DIVIDEND = "DIVIDEND"
    INTEREST = "INTEREST"
    FEE = "FEE"
    DEPOSIT = "DEPOSIT"
    WITHDRAWAL = "WITHDRAWAL"
    PRINCIPAL_REPAYMENT = "PRINCIPAL_REPAYMENT"
    ADJUSTMENT = "ADJUSTMENT"
    UNKNOWN = "UNKNOWN"


class PriceSource(StrEnum):
    """Where an asset's daily close comes from."""

    YFINANCE = "yfinance"
    JUSTETF = "justetf"
    SNAPSHOT = "snapshot"
    NONE = "none"

    @classmethod
    def _missing_(cls, value: object) -> PriceSource | None:
        """A connector's own adapter name: one cached member per name."""
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            return None
        member = str.__new__(cls, value)
        member._name_ = value.upper()
        member._value_ = value
        cls._value2member_map_[value] = member
        return member


#: Money leaves the investor: the amount is stored negative.
NEGATIVE_TYPES: frozenset[TxType] = frozenset(
    {TxType.BUY, TxType.FEE, TxType.WITHDRAWAL}
)
#: Money reaches the investor: the amount is stored positive.
POSITIVE_TYPES: frozenset[TxType] = frozenset(
    {
        TxType.SELL,
        TxType.DIVIDEND,
        TxType.INTEREST,
        TxType.DEPOSIT,
        TxType.PRINCIPAL_REPAYMENT,
    }
)
#: ``net_invested = -sum(amount)`` over these types (cash-flow cost basis).
#:
#: ``FEE`` belongs here: a commission is money that went into the position and
#: never comes back, so it raises the cost basis and lowers ``pnl`` by exactly
#: its own amount. Leaving it out would have made a fee free.
INVESTED_TYPES: frozenset[TxType] = frozenset(
    {TxType.BUY, TxType.SELL, TxType.FEE, TxType.PRINCIPAL_REPAYMENT}
)
#: ``income_cum = sum(amount)`` over these types.
INCOME_TYPES: frozenset[TxType] = frozenset(
    {TxType.DIVIDEND, TxType.INTEREST, TxType.ADJUSTMENT}
)

#: A ``BUY`` adds units; every other type's quantity keeps the sign it was given.
POSITIVE_QUANTITY_TYPES: frozenset[TxType] = frozenset({TxType.BUY})
#: A ``SELL`` removes them.
NEGATIVE_QUANTITY_TYPES: frozenset[TxType] = frozenset({TxType.SELL})

#: Currencies the UI can display totals in.
DISPLAY_CURRENCIES: tuple[str, ...] = ("CZK", "EUR", "USD")

#: Every FX rate is stored against this one base, so any pair is a ratio of two
#: columns. The repository, the FX matrix and the P2P platform asset all mean
#: this same currency, and all three read it from here.
BASE_CURRENCY = "EUR"

_FINGERPRINT_LENGTH = 16
_FINGERPRINT_PREFIX = "fp:"
_PART_SEPARATOR = "\x1f"


def normalize_amount(tx_type: TxType, value: float) -> float:
    """Return ``value`` with the sign the convention demands for ``tx_type``.

    ``ADJUSTMENT`` and ``UNKNOWN`` keep whatever sign the source gave them.
    """
    number = float(value)
    if tx_type in NEGATIVE_TYPES:
        return -abs(number)
    if tx_type in POSITIVE_TYPES:
        return abs(number)
    return number


def normalize_quantity(tx_type: TxType, value: float | None) -> float | None:
    """Return ``value`` with the sign the schema demands for ``tx_type``.

    A ``BUY`` adds units and a ``SELL`` removes them; every other type keeps the
    quantity it was given, and ``None`` stays ``None``. This mirrors
    :func:`normalize_amount`, which decides the sign of the cash side — and it
    dispatches the same way, on set membership rather than on identity, so a
    caller that hands over the plain string ``"SELL"`` (a row read back out of
    the database, a type reconstructed from JSON) is signed correctly instead
    of falling through untouched.
    """
    if value is None:
        return None
    number = float(value)
    if tx_type in POSITIVE_QUANTITY_TYPES:
        return abs(number)
    if tx_type in NEGATIVE_QUANTITY_TYPES:
        return -abs(number)
    return number


def fingerprint(*parts: object) -> str:
    """Return a stable synthetic id for a row that has no natural one.

    Parts are joined with a separator that cannot appear in the data, so
    ``("ab", "c")`` and ``("a", "bc")`` never collide. ``None`` is distinct
    from the empty string.
    """
    joined = _PART_SEPARATOR.join(
        "\x00" if part is None else str(part) for part in parts
    )
    digest = hashlib.sha1(joined.encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"{_FINGERPRINT_PREFIX}{digest[:_FINGERPRINT_LENGTH]}"


@dataclass(frozen=True, slots=True)
class NewAsset:
    """An asset as a writer knows it, before it has a database id."""

    asset_class: AssetClass
    identifier: str
    currency: str
    isin: str | None = None
    name: str | None = None
    price_source: PriceSource = PriceSource.NONE
    source_ref: str | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Asset:
    """A stored asset row."""

    id: int
    asset_class: AssetClass
    identifier: str
    currency: str
    isin: str | None
    name: str | None
    price_source: PriceSource
    source_ref: str | None
    extra: dict[str, Any]
    created_at: str


@dataclass(frozen=True, slots=True)
class Transaction:
    """A row ready for ``transactions``; ``amount`` must already be normalised."""

    asset_id: int
    date: str
    type: TxType
    amount: float
    currency: str
    source: str
    external_id: str
    quantity: float | None = None
    price: float | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PricePoint:
    """One daily close. For snapshot assets ``close`` is a total value."""

    asset_id: int
    date: str
    close: float
    currency: str
    source: str


@dataclass(frozen=True, slots=True)
class FxRate:
    """``rate`` units of ``quote`` per one unit of ``base`` on ``date``."""

    date: str
    quote: str
    rate: float
    source: str
    base: str = "EUR"


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    """A transaction plus the identity of the asset it belongs to.

    Parsers emit these; :func:`yap.core.ledger.upsert_records` resolves
    the asset and applies :func:`normalize_amount` to ``amount`` and
    :func:`normalize_quantity` to ``quantity``, so a parser may pass the
    magnitude for strictly signed types.
    """

    asset: NewAsset
    date: str
    type: TxType
    amount: float
    currency: str
    external_id: str
    quantity: float | None = None
    price: float | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class InsertResult:
    """What one batch insert did."""

    inserted: int
    skipped_duplicates: int
    duplicate_in_batch: int


@dataclass(frozen=True, slots=True)
class JobResult:
    """Outcome of one sync job, mirrored into ``sync_runs``."""

    job: str
    status: str
    rows_written: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Coverage:
    """The first and last date a series has data for; ``None`` when empty."""

    first: str | None
    last: str | None


@dataclass(frozen=True, slots=True)
class Ledger:
    """Everything the metrics layer needs, loaded in four SELECTs."""

    assets: pd.DataFrame
    transactions: pd.DataFrame
    prices: pd.DataFrame
    fx: pd.DataFrame
