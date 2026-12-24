"""P2P portfolio semantics over the unified transactions frame."""

import json

import pandas as pd
import pytest

from yap.core.metrics import p2p
from yap.core.models import TxType

PLATFORM = "Lender A"


def _tx(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": row["date"],
                "type": row["type"],
                "amount": row["amount"],
                "extra": json.dumps(
                    {
                        "raw_type": row.get("raw_type", row["type"]),
                        "loan_id": row.get("loan_id"),
                        "country": row.get("country"),
                        "loan_status": row.get("loan_status"),
                    }
                ),
            }
            for row in rows
        ]
    )


SAMPLE = _tx(
    [
        {"date": "2026-07-16", "type": "DEPOSIT", "amount": 780.0},
        {
            "date": "2026-07-17",
            "type": "BUY",
            "amount": -100.0,
            "raw_type": "INVESTMENT",
            "loan_id": "5001",
            "country": "Lithuania",
            "loan_status": "CURRENT",
        },
        {
            "date": "2026-08-17",
            "type": "PRINCIPAL_REPAYMENT",
            "amount": 40.0,
            "raw_type": "REPAYMENT_PRINCIPAL",
            "loan_id": "5001",
            "country": "Lithuania",
            "loan_status": "CURRENT",
        },
        {
            "date": "2026-08-17",
            "type": "INTEREST",
            "amount": 1.5,
            "raw_type": "REPAYMENT_INTEREST",
            "loan_id": "5001",
            "country": "Lithuania",
            "loan_status": "CURRENT",
        },
        {
            "date": "2026-09-01",
            "type": "BUY",
            "amount": -50.0,
            "raw_type": "INVESTMENT",
            "loan_id": "5002",
            "country": "Kazakhstan",
            "loan_status": "FINISHED",
        },
        {
            "date": "2026-09-02",
            "type": "ADJUSTMENT",
            "amount": 0.05,
            "raw_type": "INVESTMENT_PURCHASE_DIFF",
            "loan_id": "5002",
            "country": "Kazakhstan",
            "loan_status": "FINISHED",
        },
        {
            "date": "2026-09-03",
            "type": "UNKNOWN",
            "amount": -1.0,
            "raw_type": "SOMETHING_NEW",
        },
    ]
)


def test_expand_extra_adds_the_platform_columns() -> None:
    expanded = p2p.expand_extra(SAMPLE)

    assert set(p2p.EXTRA_FIELDS) <= set(expanded.columns)
    assert expanded.loc[1, "loan_id"] == "5001"
    assert expanded.loc[1, "raw_type"] == "INVESTMENT"
    assert expanded.loc[0, "country"] is None


def test_expand_extra_tolerates_a_missing_or_broken_extra_column() -> None:
    without = pd.DataFrame({"date": ["2026-09-01"], "type": ["BUY"], "amount": [-1.0]})
    broken = pd.DataFrame(
        {"date": ["2026-09-01"], "type": ["BUY"], "amount": [-1.0], "extra": ["oops"]}
    )

    assert p2p.expand_extra(without)["loan_id"].isna().all()
    assert p2p.expand_extra(broken)["raw_type"].isna().all()


@pytest.mark.parametrize(
    ("tx_type", "expected"),
    [
        (TxType.BUY, p2p.TxCategory.INVESTMENT),
        (TxType.PRINCIPAL_REPAYMENT, p2p.TxCategory.PRINCIPAL_IN),
        (TxType.SELL, p2p.TxCategory.PRINCIPAL_IN),
        (TxType.INTEREST, p2p.TxCategory.INCOME),
        (TxType.ADJUSTMENT, p2p.TxCategory.INCOME),
        (TxType.FEE, p2p.TxCategory.INCOME),
        (TxType.DEPOSIT, p2p.TxCategory.CASH),
        (TxType.WITHDRAWAL, p2p.TxCategory.CASH),
        (TxType.UNKNOWN, p2p.TxCategory.UNKNOWN),
        ("nonsense", p2p.TxCategory.UNKNOWN),
    ],
)
def test_categorize(tx_type: object, expected: p2p.TxCategory) -> None:
    assert p2p.categorize(str(tx_type)) is expected


def test_outstanding_principal_is_invested_minus_repaid() -> None:
    assert p2p.outstanding_principal(SAMPLE) == pytest.approx(110.0)

    history = p2p.outstanding_principal_history(SAMPLE)
    assert list(history.columns) == ["date", "outstanding"]
    assert history["outstanding"].iloc[0] == pytest.approx(100.0)
    assert history["outstanding"].iloc[-1] == pytest.approx(110.0)


def test_outstanding_principal_never_goes_negative() -> None:
    over_repaid = _tx(
        [
            {"date": "2026-07-17", "type": "BUY", "amount": -10.0, "loan_id": "1"},
            {
                "date": "2026-07-18",
                "type": "PRINCIPAL_REPAYMENT",
                "amount": 20.0,
                "loan_id": "1",
            },
        ]
    )

    assert p2p.outstanding_principal(over_repaid) == pytest.approx(0.0)


def test_earnings_are_interest_fees_and_adjustments() -> None:
    assert p2p.total_earnings(SAMPLE) == pytest.approx(1.55)

    history = p2p.earnings_history(SAMPLE)
    assert list(history.columns) == ["date", "profit_loss"]
    assert history["profit_loss"].iloc[-1] == pytest.approx(1.55)


def test_monthly_earnings_group_by_calendar_month() -> None:
    monthly = p2p.monthly_earnings(SAMPLE)

    assert list(monthly.columns) == ["month", "earnings"]
    assert list(monthly["month"].dt.strftime("%Y-%m")) == ["2026-08", "2026-09"]
    assert list(monthly["earnings"]) == [pytest.approx(1.5), pytest.approx(0.05)]


def test_idle_cash_is_the_sum_of_every_amount() -> None:
    assert p2p.idle_cash(SAMPLE) == pytest.approx(
        780.0 - 100 + 40 + 1.5 - 50 + 0.05 - 1
    )


def test_active_loans_counts_distinct_current_loans() -> None:
    assert p2p.active_loans(SAMPLE) == 1


def test_breakdown_splits_loan_level_numbers() -> None:
    by_country = p2p.breakdown(SAMPLE, dimension="country").set_index("country")

    assert list(by_country.columns) == ["outstanding", "earnings", "loans"]
    assert by_country.loc["Lithuania", "outstanding"] == pytest.approx(60.0)
    assert by_country.loc["Lithuania", "earnings"] == pytest.approx(1.5)
    assert by_country.loc["Kazakhstan", "loans"] == 1
    assert "None" not in by_country.index


def test_breakdown_by_loan_status() -> None:
    by_status = p2p.breakdown(SAMPLE, dimension="loan_status").set_index("loan_status")

    assert list(by_status.index) == ["CURRENT", "FINISHED"]
    assert by_status.loc["CURRENT", "outstanding"] == pytest.approx(60.0)
    assert by_status.loc["FINISHED", "earnings"] == pytest.approx(0.05)


def test_breakdown_rejects_an_unsupported_dimension() -> None:
    with pytest.raises(ValueError, match="asset_id"):
        p2p.breakdown(SAMPLE, dimension="asset_id")


def test_unknown_types_report_the_platform_name() -> None:
    assert p2p.unknown_types(SAMPLE) == ["SOMETHING_NEW"]


def test_unknown_types_report_each_name_once() -> None:
    repeated = _tx(
        [
            {
                "date": "2026-09-03",
                "type": "UNKNOWN",
                "amount": -1.0,
                "raw_type": "NEW",
            },
            {
                "date": "2026-09-04",
                "type": "UNKNOWN",
                "amount": -2.0,
                "raw_type": "NEW",
            },
            {"date": "2026-09-05", "type": "UNKNOWN", "amount": -3.0, "raw_type": None},
        ]
    )

    assert p2p.unknown_types(repeated) == ["NEW"]


def test_normalize_returns_the_canonical_columns() -> None:
    normalized = p2p.normalize(SAMPLE)

    assert list(normalized.columns) == [
        "date",
        "tx_type",
        "value",
        "category",
        *p2p.EXTRA_FIELDS,
    ]
    assert normalized["date"].is_monotonic_increasing
    assert normalized.loc[0, "category"] == p2p.TxCategory.CASH.value


def test_every_metric_survives_an_empty_frame() -> None:
    empty = pd.DataFrame(columns=["date", "type", "amount", "extra"])

    assert p2p.outstanding_principal(empty) == 0.0
    assert p2p.total_earnings(empty) == 0.0
    assert p2p.idle_cash(empty) == 0.0
    assert p2p.active_loans(empty) == 0
    assert p2p.unknown_types(empty) == []
    assert p2p.monthly_earnings(empty).empty
    assert p2p.breakdown(empty, dimension="country").empty
    assert p2p.outstanding_principal_history(empty).empty
    assert p2p.earnings_history(empty).empty
    assert p2p.normalize(empty).empty


def test_a_display_currency_column_can_be_measured_instead() -> None:
    frame = SAMPLE.assign(amount_display=SAMPLE["amount"] * 25.0)

    assert p2p.outstanding_principal(
        frame, amount_col="amount_display"
    ) == pytest.approx(110.0 * 25.0)


def test_a_loan_without_any_status_is_active_while_principal_is_outstanding() -> None:
    frame = _tx(
        [
            {"date": "2026-09-01", "type": "BUY", "amount": -10.0, "loan_id": "a"},
            {"date": "2026-09-01", "type": "BUY", "amount": -10.0, "loan_id": "b"},
            {
                "date": "2026-09-02",
                "type": "PRINCIPAL_REPAYMENT",
                "amount": 10.0,
                "loan_id": "b",
            },
            # Float dust left over from a repayment is not a running loan.
            {"date": "2026-09-01", "type": "BUY", "amount": -5.0, "loan_id": "c"},
            {
                "date": "2026-09-02",
                "type": "PRINCIPAL_REPAYMENT",
                "amount": 5.0 - 1e-9,
                "loan_id": "c",
            },
        ]
    )

    assert p2p.active_loans(frame) == 1


def test_a_loan_that_has_a_status_is_not_counted_by_its_principal() -> None:
    frame = _tx(
        [
            {
                "date": "2026-09-01",
                "type": "BUY",
                "amount": -10.0,
                "loan_id": "late",
                "loan_status": "LATE",
            },
            {
                "date": "2026-09-01",
                "type": "BUY",
                "amount": -10.0,
                "loan_id": "ok",
                "loan_status": "CURRENT",
            },
        ]
    )

    assert p2p.active_loans(frame) == 1
