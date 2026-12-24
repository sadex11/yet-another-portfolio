"""Domain vocabulary: enums, sign convention, identity helpers."""

import dataclasses

import pytest

from yap.core.models import (
    BASE_CURRENCY,
    DISPLAY_CURRENCIES,
    INCOME_TYPES,
    INVESTED_TYPES,
    NEGATIVE_QUANTITY_TYPES,
    NEGATIVE_TYPES,
    POSITIVE_QUANTITY_TYPES,
    POSITIVE_TYPES,
    AssetClass,
    Coverage,
    InsertResult,
    LedgerRecord,
    NewAsset,
    PriceSource,
    Transaction,
    TxType,
    fingerprint,
    normalize_amount,
    normalize_quantity,
)


def test_enum_values_match_the_schema_check_constraints() -> None:
    assert {member.value for member in AssetClass} == {
        "etf",
        "stock",
        "crypto",
        "bond",
        "fund",
        "p2p",
    }
    assert {member.value for member in PriceSource} == {
        "yfinance",
        "justetf",
        "snapshot",
        "none",
    }
    assert {member.value for member in TxType} == {
        "BUY",
        "SELL",
        "DIVIDEND",
        "INTEREST",
        "FEE",
        "DEPOSIT",
        "WITHDRAWAL",
        "PRINCIPAL_REPAYMENT",
        "ADJUSTMENT",
        "UNKNOWN",
    }


def test_enums_are_plain_strings_for_sqlite_binding() -> None:
    assert AssetClass.ETF == "etf"
    assert TxType.BUY == "BUY"
    assert f"{PriceSource("fund_shop")}" == "fund_shop"


def test_type_groups_partition_the_sign_convention() -> None:
    assert NEGATIVE_TYPES == frozenset({TxType.BUY, TxType.FEE, TxType.WITHDRAWAL})
    assert POSITIVE_TYPES == frozenset(
        {
            TxType.SELL,
            TxType.DIVIDEND,
            TxType.INTEREST,
            TxType.DEPOSIT,
            TxType.PRINCIPAL_REPAYMENT,
        }
    )
    assert not NEGATIVE_TYPES & POSITIVE_TYPES
    free = set(TxType) - NEGATIVE_TYPES - POSITIVE_TYPES
    assert free == {TxType.ADJUSTMENT, TxType.UNKNOWN}


def test_invested_and_income_groups_match_the_pl_formula() -> None:
    """A fee raises the cost basis, so ``FEE`` is invested capital, not income."""
    assert INVESTED_TYPES == frozenset(
        {TxType.BUY, TxType.SELL, TxType.FEE, TxType.PRINCIPAL_REPAYMENT}
    )
    assert INCOME_TYPES == frozenset(
        {TxType.DIVIDEND, TxType.INTEREST, TxType.ADJUSTMENT}
    )
    assert not INVESTED_TYPES & INCOME_TYPES


@pytest.mark.parametrize(
    ("tx_type", "value", "expected"),
    [
        (TxType.BUY, 100.0, -100.0),
        (TxType.BUY, -100.0, -100.0),
        (TxType.FEE, 1.5, -1.5),
        (TxType.WITHDRAWAL, -20.0, -20.0),
        (TxType.SELL, -30.0, 30.0),
        (TxType.DIVIDEND, 4.0, 4.0),
        (TxType.INTEREST, -0.25, 0.25),
        (TxType.DEPOSIT, 100.0, 100.0),
        (TxType.PRINCIPAL_REPAYMENT, -50.0, 50.0),
        (TxType.ADJUSTMENT, -0.05, -0.05),
        (TxType.ADJUSTMENT, 0.05, 0.05),
        (TxType.UNKNOWN, -7.0, -7.0),
    ],
)
def test_normalize_amount_applies_the_sign_convention(
    tx_type: TxType, value: float, expected: float
) -> None:
    assert normalize_amount(tx_type, value) == pytest.approx(expected)


def test_normalize_amount_returns_floats_and_zero_stays_zero() -> None:
    assert normalize_amount(TxType.SELL, 0.0) == 0.0
    assert normalize_amount(TxType.BUY, 0.0) == 0.0
    assert isinstance(normalize_amount(TxType.BUY, 1), float)


@pytest.mark.parametrize(
    ("tx_type", "value", "expected"),
    [
        (TxType.BUY, 3.0, 3.0),
        (TxType.BUY, -3.0, 3.0),
        (TxType.SELL, 2.0, -2.0),
        (TxType.SELL, -2.0, -2.0),
        (TxType.DIVIDEND, -1.5, -1.5),
        (TxType.PRINCIPAL_REPAYMENT, 4.0, 4.0),
        (TxType.ADJUSTMENT, -0.5, -0.5),
        (TxType.UNKNOWN, -7.0, -7.0),
    ],
)
def test_normalize_quantity_applies_the_sign_convention(
    tx_type: TxType, value: float, expected: float
) -> None:
    assert normalize_quantity(tx_type, value) == pytest.approx(expected)


def test_normalize_quantity_keeps_none_and_returns_floats() -> None:
    assert normalize_quantity(TxType.BUY, None) is None
    assert normalize_quantity(TxType.SELL, None) is None
    assert normalize_quantity(TxType.SELL, 0.0) == 0.0
    assert isinstance(normalize_quantity(TxType.BUY, 1), float)


def test_both_normalizers_dispatch_on_value_not_on_identity() -> None:
    """A type read back out of the database is a plain ``str``, not a member.

    ``TxType`` is a ``StrEnum``, so ``"SELL" == TxType.SELL`` and the set
    lookups here find it; the old ``is`` comparison on the quantity side let
    such a row through with the sign it arrived with.
    """
    plain: str = "SELL"

    assert normalize_quantity(plain, 5.0) == pytest.approx(-5.0)  # type: ignore[arg-type]
    assert normalize_quantity("BUY", -3.0) == pytest.approx(3.0)  # type: ignore[arg-type]
    assert normalize_amount(plain, -30.0) == pytest.approx(30.0)  # type: ignore[arg-type]
    assert normalize_quantity("DIVIDEND", -1.0) == pytest.approx(-1.0)  # type: ignore[arg-type]


def test_the_quantity_sign_groups_are_the_two_traded_types() -> None:
    assert POSITIVE_QUANTITY_TYPES == frozenset({TxType.BUY})
    assert NEGATIVE_QUANTITY_TYPES == frozenset({TxType.SELL})
    assert not POSITIVE_QUANTITY_TYPES & NEGATIVE_QUANTITY_TYPES


def test_the_base_currency_is_stated_once() -> None:
    assert BASE_CURRENCY == "EUR"


def test_fingerprint_is_stable_prefixed_and_order_sensitive() -> None:
    first = fingerprint("WRLD.DE", "2026-01-02", TxType.BUY, 1.0, -520.0, "EUR")
    again = fingerprint("WRLD.DE", "2026-01-02", TxType.BUY, 1.0, -520.0, "EUR")
    other = fingerprint("WRLD.DE", "2026-01-02", TxType.BUY, 2.0, -520.0, "EUR")

    assert first == again
    assert first != other
    assert first.startswith("fp:")
    assert len(first) == len("fp:") + 16


def test_fingerprint_separates_parts_so_concatenation_cannot_collide() -> None:
    assert fingerprint("ab", "c") != fingerprint("a", "bc")


def test_fingerprint_accepts_none_parts() -> None:
    assert fingerprint("X", None, 1) != fingerprint("X", "", 1)


def test_dataclasses_are_frozen_with_the_documented_defaults() -> None:
    asset = NewAsset(asset_class=AssetClass.BOND, identifier="S-24 02", currency="CZK")

    assert dataclasses.is_dataclass(asset)
    assert asset.price_source is PriceSource.NONE
    assert asset.isin is None and asset.name is None and asset.source_ref is None
    assert asset.extra is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        asset.identifier = "other"  # type: ignore[misc]


def test_transaction_and_ledger_record_defaults() -> None:
    tx = Transaction(
        asset_id=1,
        date="2026-09-10",
        type=TxType.DEPOSIT,
        amount=100.0,
        currency="EUR",
        source="Lender A",
        external_id="Lender A:1",
    )
    assert tx.quantity is None and tx.price is None and tx.extra is None

    record = LedgerRecord(
        asset=NewAsset(
            asset_class=AssetClass.P2P, identifier="Lender A", currency="EUR"
        ),
        date="2026-09-10",
        type=TxType.DEPOSIT,
        amount=100.0,
        currency="EUR",
        external_id="Lender A:1",
    )
    assert record.quantity is None and record.extra is None


def test_insert_result_and_coverage_are_comparable_values() -> None:
    assert InsertResult(1, 2, 3) == InsertResult(1, 2, 3)
    assert Coverage(None, None) == Coverage(first=None, last=None)


def test_display_currencies_are_the_three_supported_ones() -> None:
    assert DISPLAY_CURRENCIES == ("CZK", "EUR", "USD")
