"""Coinmate ``tradeHistory`` and ``balances`` payloads.

Coinmate quotes in CZK but the crypto itself is valued against USD by
yfinance, so the asset's quote currency is USD (with ``source_ref`` the
yfinance symbol) while the transaction currency is the pair's fiat leg.
``createdTimestamp`` is kept in ``extra.ts``: it is the cursor the incremental
import resumes from.

``transactionId`` identifies a trade, and the trade's fee is booked as a second
record, so both ids are namespaced (``trade:`` / ``fee:``) rather than left bare
-- every Coinmate row shares one ``source``, and the two rows of one trade would
otherwise have to fight over the same ``external_id``.

One deliberate assumption: a ``tradeHistory`` item states a fee *amount* but no
fee *currency*, and ``feeType`` classifies the fee (``MAKER``/``TAKER``) rather
than denominating it, so every FEE row is booked in the pair's quote currency --
CZK for ``BTC_CZK``. That has not been checked against a live payload; it must be
before the M7 sync importer goes live, because if Coinmate charges a BUY fee in
the base asset instead, those fee rows would be silently understated (a fraction
of a bitcoin booked as a handful of crowns) rather than rejected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from yap.core.models import (
    AssetClass,
    LedgerRecord,
    NewAsset,
    PriceSource,
    TxType,
)
from yap.core.parsers.common import (
    ParseError,
    ParseResult,
    parse_amount,
    parse_optional_str,
)

#: Identifier of the fiat balance snapshot asset, e.g. ``COINMATE_CZK``.
FIAT_ASSET_TEMPLATE = "COINMATE_{currency}"

#: Namespaces for Coinmate's own ids, so a trade and its fee cannot collide.
TRADE_ID_PREFIX = "trade:"
FEE_ID_PREFIX = "fee:"

_SIDES: dict[str, TxType] = {"BUY": TxType.BUY, "SELL": TxType.SELL}


def parse_trade_history(
    items: Sequence[Mapping[str, Any]], pair: str
) -> ParseResult[LedgerRecord]:
    """Turn a ``tradeHistory`` page into BUY/SELL records plus their fees.

    An item that is not a trade — a deposit, a withdrawal, anything whose
    ``type`` is not ``BUY``/``SELL`` — is passed over in silence; the endpoint
    returns them by design. An item that *is* a trade and cannot be read (no
    ``transactionId`` to dedupe on, an unusable amount, price or timestamp)
    lands in ``skipped_rows``, so a sync run can report the page it partly
    dropped instead of quietly importing less than it fetched.
    """
    base, quote = _split_pair(pair)
    asset = NewAsset(
        asset_class=AssetClass.CRYPTO,
        identifier=base,
        currency="USD",
        name=base,
        price_source=PriceSource.YFINANCE,
        source_ref=f"{base}-USD",
    )

    records: list[LedgerRecord] = []
    skipped_rows: list[tuple[int, str]] = []
    for index, item in enumerate(items):
        tx_type = _SIDES.get(str(item.get("type", "")).strip().upper())
        if tx_type is None:
            continue
        transaction_id = parse_optional_str(item.get("transactionId"))
        if transaction_id is None:
            skipped_rows.append((index, "no transactionId on a trade"))
            continue

        try:
            quantity = abs(parse_amount(item.get("amount")))
            unit_price = parse_amount(item.get("price"))
            timestamp = int(parse_amount(item.get("createdTimestamp")))
        except ParseError as exc:
            skipped_rows.append((index, f"{transaction_id}: {exc}"))
            continue

        traded_on = datetime.fromtimestamp(timestamp / 1000, tz=UTC).date().isoformat()
        fee = _fee(item)
        extra: dict[str, Any] = {
            "ts": timestamp,
            "order_id": parse_optional_str(item.get("orderId")),
            "fee": fee,
        }
        # Only when the payload states one: an absent ``feeType`` must leave no
        # key behind, so ``extra`` stays exactly the three documented fields.
        fee_type = parse_optional_str(item.get("feeType"))
        if fee_type is not None:
            extra["fee_type"] = fee_type

        records.append(
            LedgerRecord(
                asset=asset,
                date=traded_on,
                type=tx_type,
                amount=quantity * unit_price,
                currency=quote,
                external_id=f"{TRADE_ID_PREFIX}{transaction_id}",
                quantity=quantity if tx_type is TxType.BUY else -quantity,
                price=unit_price,
                extra=extra,
            )
        )

        if fee:
            # The fee row *is* the fee, so it carries the trade's context minus
            # the redundant ``fee`` field.
            fee_extra = {key: value for key, value in extra.items() if key != "fee"}
            records.append(
                LedgerRecord(
                    asset=asset,
                    date=traded_on,
                    type=TxType.FEE,
                    amount=fee,
                    currency=quote,
                    external_id=f"{FEE_ID_PREFIX}{transaction_id}",
                    extra=fee_extra,
                )
            )
    return ParseResult(records=records, skipped_rows=skipped_rows)


def parse_balances(data: Mapping[str, Any]) -> dict[str, float]:
    """Return ``{currency: balance}`` from a ``balances`` payload."""
    section = data.get("data", data)
    if not isinstance(section, Mapping):
        return {}

    balances: dict[str, float] = {}
    for currency, entry in section.items():
        if not isinstance(entry, Mapping):
            continue
        try:
            balances[str(currency).upper()] = parse_amount(entry.get("balance"))
        except ParseError:
            continue
    return balances


def _split_pair(pair: str) -> tuple[str, str]:
    """Return the pair's ``(base, quote)`` legs, e.g. ``BTC_CZK``."""
    parts = pair.upper().split("_")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Unusable Coinmate pair {pair!r}; expected e.g. 'BTC_CZK'")
    return parts[0], parts[1]


def _fee(item: Mapping[str, Any]) -> float | None:
    """Return the trade's fee as a magnitude, or ``None`` when unusable."""
    try:
        return abs(parse_amount(item.get("fee")))
    except ParseError:
        return None
