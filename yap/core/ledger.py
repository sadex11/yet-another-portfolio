"""The one road into ``transactions``.

Sync jobs, CLI imports, UI uploads and manual forms all end up here, so the
sign convention and the asset-creation rule are applied exactly once. The
assets a batch needs and the transactions themselves commit together: a failed
insert leaves no half-created asset behind.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from yap.core.db.connection import transaction as write_transaction
from yap.core.models import (
    BASE_CURRENCY,
    AssetClass,
    InsertResult,
    LedgerRecord,
    NewAsset,
    PriceSource,
    Transaction,
    TxType,
    normalize_amount,
    normalize_quantity,
)
from yap.core.parsers.p2p import P2PTransaction
from yap.core.repositories import assets, transactions

#: Statement types with a meaning of their own.
P2P_TYPE_MAP: dict[str, TxType] = {
    "INVESTMENT": TxType.BUY,
    "INVESTMENT_PURCHASE_DIFF": TxType.ADJUSTMENT,
    # A secondary market purchase does not end in a name a
    # suffix rule; the sale side (``..._SALE_PRINCIPAL``) does.
    "SECONDARY_MARKET_PURCHASE": TxType.BUY,
    # Tax and platform fees are costs, not income: ``ADJUSTMENT`` keeps their
    # (negative) sign in earnings, whereas ``FEE`` would count as invested
    # capital. They also must beat the ``_FEE`` suffix rule below, hence exact.
    "TAX_WITHHOLDING": TxType.ADJUSTMENT,
    "PLATFORM_FEE": TxType.ADJUSTMENT,
    "DEPOSIT": TxType.DEPOSIT,
    "WITHDRAWAL": TxType.WITHDRAWAL,
}
#: Anything ending in this repays principal, whichever product it came from.
PRINCIPAL_SUFFIX = "_PRINCIPAL"
#: Everything ending in one of these is earnings.
INCOME_SUFFIXES: tuple[str, ...] = ("_INTEREST", "_FEE", "_PENALTY")
#: A P2P platform account is denominated in euro -- the same euro every FX rate
#: is quoted against; per-row currency is kept as is.
P2P_ASSET_CURRENCY = BASE_CURRENCY


def upsert_records(
    conn: sqlite3.Connection,
    records: Sequence[LedgerRecord],
    *,
    source: str,
    in_transaction: bool = False,
) -> InsertResult:
    """Store ``records`` under ``source``; already-known rows are ignored.

    Set ``in_transaction`` when the caller already holds a write transaction
    (``migrate_legacy`` does: the whole migration commits or rolls back as
    one). It exists so that such a caller can still come through this door
    rather than re-implementing the record-to-transaction mapping beside it --
    which is how a second copy of the sign convention gets written.
    """
    if not records:
        return InsertResult(inserted=0, skipped_duplicates=0, duplicate_in_batch=0)

    if in_transaction:
        return _write(conn, records, source)
    with write_transaction(conn) as active:
        return _write(active, records, source)


def _write(
    conn: sqlite3.Connection, records: Sequence[LedgerRecord], source: str
) -> InsertResult:
    """Resolve every record's asset, apply the sign convention, insert."""
    rows = [
        Transaction(
            asset_id=assets.get_or_create(conn, record.asset),
            date=record.date,
            type=record.type,
            amount=normalize_amount(record.type, record.amount),
            currency=record.currency,
            source=source,
            external_id=record.external_id,
            quantity=normalize_quantity(record.type, record.quantity),
            price=record.price,
            extra=record.extra,
        )
        for record in records
    ]
    return transactions.insert_many(conn, rows, in_transaction=True)


def map_p2p_type(raw_type: str) -> TxType:
    """Map a platform transaction type onto its portfolio meaning.

    An unrecognised type becomes ``UNKNOWN`` and is excluded from every
    metric, so a new export type can never silently distort a total.
    """
    key = str(raw_type).strip().upper()
    if key in P2P_TYPE_MAP:
        return P2P_TYPE_MAP[key]
    if key.endswith(PRINCIPAL_SUFFIX):
        return TxType.PRINCIPAL_REPAYMENT
    if key.endswith(INCOME_SUFFIXES):
        return TxType.INTEREST
    return TxType.UNKNOWN


def p2p_records(txs: Sequence[P2PTransaction], platform: str) -> list[LedgerRecord]:
    """Turn parsed P2P rows into ledger records for one platform asset."""
    if not txs:
        return []

    asset = NewAsset(
        asset_class=AssetClass.P2P,
        identifier=platform,
        currency=P2P_ASSET_CURRENCY,
        name=platform,
        price_source=PriceSource.NONE,
    )
    return [
        LedgerRecord(
            asset=asset,
            date=tx.date,
            type=map_p2p_type(tx.tx_type),
            amount=tx.amount,
            currency=tx.currency,
            external_id=f"{platform}:{tx.external_id}",
            extra={
                "raw_type": tx.tx_type,
                "loan_id": tx.loan_id,
                "country": tx.country,
                "loan_status": tx.loan_status,
            },
        )
        for tx in txs
    ]
