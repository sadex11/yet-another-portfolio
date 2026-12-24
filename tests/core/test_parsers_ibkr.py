"""IBKR Flex CSV: multi-section files, trades, dividends and tax."""

import pytest

from yap.core.models import AssetClass, PriceSource, TxType
from yap_ext.ibkr.parser import (
    CASH_COLUMNS,
    TRADE_COLUMNS,
    find_section,
    parse_flex_cash_transactions,
    parse_flex_trades,
    section_present,
)

FLEX = """\
ClientAccountID,AccountAlias
U1234567,
CurrencyPrimary,Symbol,ISIN,AssetClass,DateTime,Quantity,TradePrice,Buy/Sell,TradeID
EUR,WRLD,XX0000000017,STK,20260302;101500,2,520.4,BUY,7788001
EUR,WRLD,XX0000000017,STK,20260401;120000,-1,540.0,SELL,7788002
EUR,EUR.CZK,,CASH,20260302;101500,1000,25.1,BUY,7788003
USD,CASHX,,CASH,20260302;101500,100,1.0,BUY,7788004
Currency,Symbol,ISIN,DateTime,Amount,Type,TransactionID
EUR,WRLD,XX0000000017,20260415;202000,12.5,Dividends,99001
EUR,WRLD,XX0000000017,20260415;202000,-1.88,Withholding Tax,99002
EUR,WRLD,XX0000000017,20260415,3.0,Payment In Lieu Of Dividends,99003
EUR,,,20260415;202000,5.0,Dividends,99004
"""

SYMBOL_MAP = {"WRLC": "WRLD.DE", "WRLD": "WRLD.DE"}


def test_find_section_returns_the_rows_of_one_header() -> None:
    rows = find_section(FLEX, ("Currency", "Symbol", "Amount", "Type"))

    assert len(rows) == 4
    assert rows[0]["Type"] == "Dividends"


def test_find_section_returns_nothing_when_the_header_is_absent() -> None:
    assert find_section(FLEX, ("Nope", "Missing")) == []


def test_trades_become_buy_and_sell_records() -> None:
    records = parse_flex_trades(FLEX, SYMBOL_MAP).records

    assert [record.type for record in records] == [TxType.BUY, TxType.SELL]
    buy, sell = records
    assert buy.asset.identifier == "WRLD.DE"
    assert buy.asset.isin == "XX0000000017"
    assert buy.asset.asset_class is AssetClass.ETF
    assert buy.asset.price_source is PriceSource.YFINANCE
    assert buy.date == "2026-03-02"
    assert buy.quantity == pytest.approx(2.0)
    assert buy.price == pytest.approx(520.4)
    assert buy.amount == pytest.approx(1040.8)
    assert buy.currency == "EUR"
    assert buy.external_id == "trade:7788001"

    assert sell.quantity == pytest.approx(-1.0)
    assert sell.amount == pytest.approx(540.0)


def test_cash_and_fx_rows_are_excluded() -> None:
    records = parse_flex_trades(FLEX, SYMBOL_MAP).records

    assert {record.asset.identifier for record in records} == {"WRLD.DE"}


def test_a_missing_trade_id_falls_back_to_a_fingerprint() -> None:
    text = (
        "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell\n"
        "EUR,WRLD,20260302;101500,2,520.4,BUY\n"
    )

    records = parse_flex_trades(text, {}).records

    assert records[0].external_id.startswith("fp:")


def test_a_trades_section_that_is_absent_yields_nothing() -> None:
    assert parse_flex_trades("Currency,Symbol\nEUR,X\n", {}).records == []


def test_cash_transactions_map_dividends_and_withholding_tax() -> None:
    records = parse_flex_cash_transactions(FLEX, symbol_map=SYMBOL_MAP).records

    assert [record.type for record in records] == [TxType.DIVIDEND, TxType.FEE]
    dividend, tax = records
    assert dividend.amount == pytest.approx(12.5)
    assert dividend.external_id == "cash:99001"
    assert dividend.date == "2026-04-15"
    assert dividend.asset.identifier == "WRLD.DE"
    assert tax.amount == pytest.approx(-1.88)
    assert tax.external_id == "cash:99002"


def test_a_dividend_lands_on_the_same_asset_as_its_trades() -> None:
    trade = parse_flex_trades(FLEX, SYMBOL_MAP).records[0]
    dividend = parse_flex_cash_transactions(FLEX, symbol_map=SYMBOL_MAP).records[0]

    assert dividend.asset.identifier == trade.asset.identifier
    assert dividend.asset.price_source is trade.asset.price_source


def test_unmapped_cash_types_and_symbol_less_rows_are_skipped() -> None:
    records = parse_flex_cash_transactions(FLEX).records

    assert all(
        record.external_id not in {"cash:99003", "cash:99004"} for record in records
    )


def test_a_date_without_a_time_component_still_parses() -> None:
    text = (
        "Currency,Symbol,DateTime,Amount,Type,TransactionID\n"
        "EUR,WRLD,20260415,12.5,Dividends,99001\n"
    )

    assert parse_flex_cash_transactions(text).records[0].date == "2026-04-15"


def test_the_asset_class_is_a_parameter() -> None:
    records = parse_flex_trades(FLEX, SYMBOL_MAP, asset_class=AssetClass.STOCK).records

    assert records[0].asset.asset_class is AssetClass.STOCK


def test_malformed_rows_do_not_abort_the_whole_file() -> None:
    text = (
        "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell,TradeID\n"
        "EUR,WRLD,notadate,2,520.4,BUY,1\n"
        "EUR,WRLD,20260302;101500,x,520.4,BUY,2\n"
        "EUR,WRLD,20260302;101500,2,520.4,BUY,3\n"
    )

    records = parse_flex_trades(text, {}).records

    assert [record.external_id for record in records] == ["trade:3"]


def test_a_following_section_of_the_same_width_is_not_read_as_trades() -> None:
    text = (
        "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell,TradeID\n"
        "EUR,WRLD,20260302;101500,2,520.4,BUY,7788001\n"
        "Symbol,ISIN,DateTime,Quantity,MarkPrice,Side,PositionID\n"
        "WRLD,XX0000000017,20260430;000000,9,600.0,BUY,POS1\n"
    )

    records = parse_flex_trades(text, {}).records

    assert [record.external_id for record in records] == ["trade:7788001"]
    assert records[0].quantity == pytest.approx(2.0)


def test_a_data_row_of_words_is_not_mistaken_for_a_header() -> None:
    text = (
        "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell,TradeID\n"
        "EUR,WRLD,20260302;101500,2,520.4,BUY,1\n"
        "EUR,VWCE,20260303;101500,3,120.0,BUY,2\n"
    )

    records = parse_flex_trades(text, {}).records

    assert [record.external_id for record in records] == ["trade:1", "trade:2"]


def test_section_present_reports_a_header_even_with_no_rows() -> None:
    text = "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell\n"

    assert section_present(text, TRADE_COLUMNS) is True
    assert parse_flex_trades(text, {}).records == []


def test_section_present_is_false_when_the_header_is_absent() -> None:
    text = "ClientAccountID,AccountAlias\nU1234567,\n"

    assert section_present(text, TRADE_COLUMNS) is False
    assert section_present(FLEX, CASH_COLUMNS) is True


def test_a_trade_that_cannot_be_read_is_reported_not_lost() -> None:
    """An unattended sync has to be able to say what it dropped."""
    text = (
        "CurrencyPrimary,Symbol,DateTime,Quantity,TradePrice,Buy/Sell,TradeID\n"
        "EUR,WRLD,notadate,2,520.4,BUY,1\n"
        "EUR,VWCE,20260302;101500,2,520.4,BUY,2\n"
    )

    parsed = parse_flex_trades(text, {})

    assert [record.external_id for record in parsed.records] == ["trade:2"]
    assert parsed.skipped_rows == [(0, "WRLD: unparsable date: 'notadate'")]


def test_an_unreadable_dividend_is_reported_but_an_untracked_type_is_not() -> None:
    text = (
        "Currency,Symbol,DateTime,Amount,Type,TransactionID\n"
        "EUR,WRLD,20260415,notanumber,Dividends,99001\n"
        "EUR,WRLD,20260415,3.0,Payment In Lieu Of Dividends,99003\n"
    )

    parsed = parse_flex_cash_transactions(text)

    assert parsed.records == []
    assert [index for index, _ in parsed.skipped_rows] == [0]


def test_a_bare_symbol_is_a_justetf_alias_only_with_an_isin() -> None:
    # Neither ticker is one of the shared table's aliases (unlike "WRLD"), so
    # ``price_source_for_symbol`` sees the bare symbol this test is about.
    text = (
        "CurrencyPrimary,Symbol,ISIN,DateTime,Quantity,TradePrice,Buy/Sell,TradeID\n"
        "EUR,VUAA,XX0000000041,20260302;101500,2,520.4,BUY,1\n"
        "EUR,VWCE,,20260302;101500,2,100.0,BUY,2\n"
    )

    with_isin, without = parse_flex_trades(text, {}).records

    assert with_isin.asset.price_source is PriceSource.JUSTETF
    assert without.asset.price_source is PriceSource.NONE
