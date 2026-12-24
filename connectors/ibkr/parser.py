"""Interactive Brokers Flex statement (CSV) parser.

A Flex statement concatenates sections, each with its own header row, so a
section is found by scanning for the header that carries the columns wanted and
ends at the next header-shaped row. Cash-settlement rows (``AssetClass ==
CASH``) and FX pairs such as ``EUR.CZK`` are not positions and are dropped.

Two deliberate limits:

* Commissions are not parsed. ``amount`` is ``quantity * price``, so the cost
  basis this yields is gross of IBKR's commission.
* A withholding-tax *reversal* arrives as a positive ``Withholding Tax`` row.
  It is mapped to ``FEE`` like any other, and ``normalize_amount`` forces every
  ``FEE`` negative, so a reversal would be booked as a second charge rather
  than a refund. No such row has been seen in an export; if one appears it
  needs its own type, not a sign tweak here.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator, Mapping, Sequence

from yap.core.models import (
    AssetClass,
    LedgerRecord,
    NewAsset,
    TxType,
    fingerprint,
)
from yap.core.parsers.common import (
    ParseError,
    ParseResult,
    parse_amount,
    price_source_for_symbol,
)
from yap.core.symbols import translate

TRADE_COLUMNS: tuple[str, ...] = (
    "CurrencyPrimary",
    "Symbol",
    "DateTime",
    "Quantity",
    "TradePrice",
    "Buy/Sell",
)
CASH_COLUMNS: tuple[str, ...] = ("Currency", "Symbol", "DateTime", "Amount", "Type")

#: Cash-transaction types that mean something to the portfolio.
CASH_TYPES: dict[str, TxType] = {
    "Dividends": TxType.DIVIDEND,
    "Withholding Tax": TxType.FEE,
}

#: ``EUR.CZK`` and friends are currency conversions, not holdings.
FX_SYMBOL = re.compile(r"^[A-Z]{3}\.[A-Z]{3}$")

#: Namespaces for IBKR's own ids, so they cannot collide with another source's.
TRADE_ID_PREFIX = "trade:"
CASH_ID_PREFIX = "cash:"

#: A column name: a word, never a number, date stamp or amount.
_HEADER_CELL = re.compile(r"^[A-Za-z][A-Za-z0-9 /_.-]*$")


def section_present(text: str, columns: Sequence[str]) -> bool:
    """Return whether the statement carries a section with ``columns``.

    A section whose header is there but whose body is empty is a period with
    no activity; a missing header means the Flex query does not include that
    section at all. The importer needs to tell those two apart.
    """
    wanted = set(columns)
    return any(wanted <= set(cells) for cells in _rows(text))


def find_section(text: str, columns: Sequence[str]) -> list[dict[str, str]]:
    """Return the rows of the first section whose header holds ``columns``.

    The section ends at the next header-shaped row -- every cell a word, none
    of them a number -- or at the end of the file. Width is not a boundary: a
    following section that happens to be as wide as this one would otherwise be
    zipped into this header and read as phantom rows.
    """
    wanted = set(columns)
    rows: list[dict[str, str]] = []
    header: list[str] | None = None

    for cells in _rows(text):
        if header is None:
            if wanted <= set(cells):
                header = cells
            continue
        if _is_header_row(cells):
            break
        if len(cells) != len(header):
            continue  # A ragged row belongs to nothing; drop it.
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def parse_flex_trades(
    text: str,
    symbol_map: Mapping[str, str],
    *,
    asset_class: AssetClass = AssetClass.ETF,
) -> ParseResult[LedgerRecord]:
    """Return BUY/SELL records for every real trade in the statement.

    Rows that are not trades — an FX pair, a cash settlement, a corporate
    action with no side — are passed over in silence: a Flex statement holds
    them by design. A row that *is* a trade and still cannot be read lands in
    ``skipped_rows`` with its reason, so an unattended sync can report what it
    dropped instead of losing it.
    """
    records: list[LedgerRecord] = []
    skipped_rows: list[tuple[int, str]] = []
    for index, row in enumerate(find_section(text, TRADE_COLUMNS)):
        symbol = row.get("Symbol", "").strip()
        if not symbol or FX_SYMBOL.match(symbol):
            continue
        if row.get("AssetClass", "").strip().upper() == "CASH":
            continue

        side = row.get("Buy/Sell", "").strip().upper()
        if side not in {"BUY", "SELL"}:
            continue

        try:
            traded_on = _flex_date(row.get("DateTime", ""))
            quantity = abs(parse_amount(row.get("Quantity")))
            unit_price = parse_amount(row.get("TradePrice"))
        except ParseError as exc:
            skipped_rows.append((index, f"{symbol}: {exc}"))
            continue

        tx_type = TxType.BUY if side == "BUY" else TxType.SELL
        # ``translate`` is the same function ``migrate_legacy`` calls: a symbol
        # this account trades under a ticker the legacy database also knew by
        # another name must land on that same asset, or the sync creates a
        # second one for a holding that is already there. ``symbol_map`` is the
        # caller's own override and wins, exactly as it does for the migration.
        mapped = translate(symbol, symbol_map)
        amount = quantity * unit_price
        currency = row.get("CurrencyPrimary", "").strip().upper()
        trade_id = row.get("TradeID", "").strip()
        external_id = (
            f"{TRADE_ID_PREFIX}{trade_id}"
            if trade_id
            else fingerprint(mapped, traded_on, tx_type, quantity, amount, currency)
        )

        records.append(
            LedgerRecord(
                asset=_asset(mapped, currency, row, asset_class),
                date=traded_on,
                type=tx_type,
                amount=amount,
                currency=currency,
                external_id=external_id,
                quantity=quantity if tx_type is TxType.BUY else -quantity,
                price=unit_price,
            )
        )
    return ParseResult(records=records, skipped_rows=skipped_rows)


def parse_flex_cash_transactions(
    text: str,
    *,
    symbol_map: Mapping[str, str] | None = None,
    asset_class: AssetClass = AssetClass.ETF,
) -> ParseResult[LedgerRecord]:
    """Return DIVIDEND and FEE records from the Cash Transactions section.

    ``symbol_map`` is applied exactly as it is to trades, so a dividend lands
    on the same asset as the trades that earned it.

    A cash type the portfolio has no meaning for, and a row with no symbol to
    hang the money on, are passed over in silence. A row of a type that *is*
    tracked and still cannot be read is reported in ``skipped_rows``.
    """
    mapping: Mapping[str, str] = symbol_map or {}
    records: list[LedgerRecord] = []
    skipped_rows: list[tuple[int, str]] = []
    for index, row in enumerate(find_section(text, CASH_COLUMNS)):
        tx_type = CASH_TYPES.get(row.get("Type", "").strip())
        symbol = row.get("Symbol", "").strip()
        if tx_type is None or not symbol:
            continue

        try:
            paid_on = _flex_date(row.get("DateTime", ""))
            amount = parse_amount(row.get("Amount"))
        except ParseError as exc:
            skipped_rows.append((index, f"{symbol}: {exc}"))
            continue

        mapped = translate(symbol, mapping)
        currency = row.get("Currency", "").strip().upper()
        transaction_id = row.get("TransactionID", "").strip()
        external_id = (
            f"{CASH_ID_PREFIX}{transaction_id}"
            if transaction_id
            else fingerprint(mapped, paid_on, tx_type, None, amount, currency)
        )

        records.append(
            LedgerRecord(
                asset=_asset(mapped, currency, row, asset_class),
                date=paid_on,
                type=tx_type,
                amount=amount,
                currency=currency,
                external_id=external_id,
            )
        )
    return ParseResult(records=records, skipped_rows=skipped_rows)


def _asset(
    symbol: str,
    currency: str,
    row: Mapping[str, str],
    asset_class: AssetClass,
) -> NewAsset:
    """Return the asset a trade or cash row belongs to."""
    isin = row.get("ISIN", "").strip() or None
    return NewAsset(
        asset_class=asset_class,
        identifier=symbol,
        currency=currency,
        isin=isin,
        price_source=price_source_for_symbol(symbol, isin=isin),
    )


def _rows(text: str) -> Iterator[list[str]]:
    """Yield the statement's non-empty rows as stripped cells."""
    for raw in csv.reader(io.StringIO(text)):
        cells = [cell.strip() for cell in raw]
        if any(cells):
            yield cells


def _is_header_row(cells: Sequence[str]) -> bool:
    """Return whether a row reads as a header, i.e. starts a new section."""
    return bool(cells) and all(
        _HEADER_CELL.match(cell) and not _is_number(cell) for cell in cells
    )


def _is_number(cell: str) -> bool:
    """Return whether a cell is a number -- ``nan`` and ``inf`` included."""
    try:
        float(cell)
    except ValueError:
        return False
    return True


def _flex_date(value: str) -> str:
    """Turn ``YYYYMMDD`` or ``YYYYMMDD;HHMMSS`` into ``YYYY-MM-DD``."""
    day = value.split(";")[0].strip()
    if len(day) != 8 or not day.isdigit():
        raise ParseError(f"unparsable date: {value!r}")
    return f"{day[:4]}-{day[4:6]}-{day[6:]}"
