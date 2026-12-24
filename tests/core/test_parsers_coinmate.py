"""Coinmate trade history and balances."""

from typing import Any

import pytest

from yap.core.models import AssetClass, PriceSource, TxType
from yap_ext.coinmate.parser import parse_balances, parse_trade_history


def _trade(**overrides: Any) -> dict[str, Any]:
    trade: dict[str, Any] = {
        "transactionId": 55501,
        "createdTimestamp": 1789977600000,  # 2026-09-21 08:00 (UTC)
        "type": "BUY",
        "price": 2_100_000.0,
        "amount": 0.0005,
        "fee": 3.15,
        "orderId": 900123,
        "currencyPair": "BTC_CZK",
    }
    trade.update(overrides)
    return trade


def test_a_buy_becomes_a_crypto_buy_plus_a_fee() -> None:
    records = parse_trade_history([_trade()], "BTC_CZK").records

    assert [record.type for record in records] == [TxType.BUY, TxType.FEE]
    buy, fee = records
    assert buy.asset.asset_class is AssetClass.CRYPTO
    assert buy.asset.identifier == "BTC"
    assert buy.asset.currency == "USD"
    assert buy.asset.source_ref == "BTC-USD"
    assert buy.asset.price_source is PriceSource.YFINANCE
    assert buy.currency == "CZK"
    assert buy.date == "2026-09-21"
    assert buy.quantity == pytest.approx(0.0005)
    assert buy.price == pytest.approx(2_100_000.0)
    assert buy.amount == pytest.approx(1050.0)
    assert buy.external_id == "trade:55501"
    assert buy.extra == {"ts": 1789977600000, "order_id": "900123", "fee": 3.15}

    assert fee.amount == pytest.approx(3.15)
    assert fee.quantity is None
    assert fee.currency == "CZK"
    assert fee.external_id == "fee:55501"


def test_a_sell_has_a_negative_quantity() -> None:
    records = parse_trade_history([_trade(type="SELL")], "BTC_CZK").records

    assert records[0].type is TxType.SELL
    assert records[0].quantity == pytest.approx(-0.0005)
    assert records[0].amount == pytest.approx(1050.0)


def test_a_zero_fee_produces_no_fee_row() -> None:
    records = parse_trade_history([_trade(fee=0)], "BTC_CZK").records

    assert [record.type for record in records] == [TxType.BUY]


def test_an_unparsable_fee_produces_no_fee_row() -> None:
    records = parse_trade_history([_trade(fee=None)], "BTC_CZK").records

    assert [record.type for record in records] == [TxType.BUY]
    assert records[0].extra == {
        "ts": 1789977600000,
        "order_id": "900123",
        "fee": None,
    }


def test_a_fee_type_is_carried_when_the_payload_has_one() -> None:
    records = parse_trade_history([_trade(feeType="TAKER")], "BTC_CZK").records

    assert records[0].extra is not None
    assert records[0].extra["fee_type"] == "TAKER"
    assert records[1].extra is not None
    assert records[1].extra["fee_type"] == "TAKER"


def test_unknown_trade_types_are_ignored() -> None:
    assert parse_trade_history([_trade(type="TRANSFER")], "BTC_CZK").records == []


def test_malformed_items_are_skipped() -> None:
    items = [_trade(amount="lots"), _trade(transactionId=None), _trade()]

    records = parse_trade_history(items, "BTC_CZK").records

    assert [record.external_id for record in records if record.type is TxType.BUY] == [
        "trade:55501"
    ]


def test_a_dropped_trade_is_reported_but_a_non_trade_is_not() -> None:
    """A sync that imports less than it fetched has to be able to say so."""
    items = [
        _trade(type="TRANSFER"),
        _trade(amount="lots"),
        _trade(transactionId=None),
        _trade(),
    ]

    parsed = parse_trade_history(items, "BTC_CZK")

    assert [index for index, _ in parsed.skipped_rows] == [1, 2]
    assert parsed.skipped_rows[1][1] == "no transactionId on a trade"


def test_the_date_is_the_utc_calendar_day() -> None:
    # 2026-09-21 23:30 UTC: already the 22nd in Prague, but the day is UTC's.
    records = parse_trade_history(
        [_trade(createdTimestamp=1790033400000)], "BTC_CZK"
    ).records

    assert records[0].date == "2026-09-21"


def test_an_unparsable_timestamp_is_skipped() -> None:
    assert (
        parse_trade_history([_trade(createdTimestamp="soon")], "BTC_CZK").records == []
    )


def test_the_pair_decides_the_asset_and_the_transaction_currency() -> None:
    records = parse_trade_history([_trade(transactionId=1)], "ETH_EUR").records

    assert records[0].asset.identifier == "ETH"
    assert records[0].asset.source_ref == "ETH-USD"
    assert records[0].currency == "EUR"


def test_an_unusable_pair_is_rejected() -> None:
    with pytest.raises(ValueError, match="BTCCZK"):
        parse_trade_history([_trade()], "BTCCZK")


def test_parse_balances_reads_the_data_envelope() -> None:
    payload = {
        "error": False,
        "data": {
            "CZK": {"currency": "CZK", "balance": 100.17, "reserved": 0.0},
            "BTC": {"currency": "BTC", "balance": 0.0005, "reserved": 0.0},
        },
    }

    assert parse_balances(payload) == {
        "CZK": pytest.approx(100.17),
        "BTC": pytest.approx(0.0005),
    }


def test_parse_balances_accepts_a_bare_mapping_and_skips_junk() -> None:
    payload = {"CZK": {"balance": "12.5"}, "XXX": {"balance": None}, "YYY": 5}

    assert parse_balances(payload) == {"CZK": pytest.approx(12.5)}


def test_parse_balances_on_an_empty_payload() -> None:
    assert parse_balances({}) == {}
    assert parse_balances({"data": {}}) == {}


def test_parse_balances_on_a_null_data_envelope() -> None:
    assert parse_balances({"error": False, "data": None}) == {}


def test_repeated_transaction_ids_are_emitted_verbatim() -> None:
    # Collapsing duplicates is the repository's job, not the parser's.
    records = parse_trade_history([_trade(), _trade()], "BTC_CZK").records

    assert [record.external_id for record in records] == [
        "trade:55501",
        "fee:55501",
        "trade:55501",
        "fee:55501",
    ]
