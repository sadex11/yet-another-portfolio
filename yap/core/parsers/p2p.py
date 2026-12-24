"""One row of a peer-to-peer lending statement, whatever platform wrote it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class P2PTransaction:
    """A statement row; ``tx_type`` is the platform's own word, upper-cased."""

    external_id: str
    date: str
    tx_type: str
    amount: float
    currency: str
    loan_id: str | None = None
    country: str | None = None
    loan_status: str | None = None
