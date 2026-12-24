"""Share splits: putting the ledger into the units the prices are quoted in.

Price sources hand back split-adjusted history: after a 1:80 split, justETF
and yfinance divide every past close by 80. The ledger keeps what the broker
recorded, in the units of the day. :func:`adjust_for_splits` puts a trade into
today's units -- quantity times, price divided by, every later split's ratio --
so ``quantity x close`` is in one unit system on every day. ``amount`` is cash
and never changes.

:func:`detect_rescale` is the other half: it notices that a source has
rescaled history we already stored, which is how a split nobody recorded shows
up. Both are pure.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import pandas as pd

#: Two closes for the same day agree when they differ by at most this much.
#: Wide enough for a provider revising a close, narrow enough that no real
#: split (the smallest common one is 3:2) can hide in it.
RESCALE_TOLERANCE = 0.03
#: Fewer rescaled days than this is a bad print, not a rescaled history.
MIN_RESCALED_DAYS = 3
#: A rescale factor within this of a small fraction is that split's ratio.
RATIO_TOLERANCE = 0.005
#: Denominators a split ratio is tried against: 2:1, 3:2, 5:4, 1:80, 10:1 ...
_RATIO_DENOMINATORS: tuple[int, ...] = (1, 2, 3, 4)
#: ... and only with a numerator this small: 5:4 is a split, 112:3 is not.
_MAX_FRACTION_NUMERATOR = 10


def adjust_for_splits(tx: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Return ``tx`` with ``quantity`` and ``price`` in post-split units.

    A trade is adjusted by every split of its asset dated *after* it: the split
    date is the ex-date, so a trade on that day is already in the new units.
    Rows without a quantity or a price keep their ``NaN``/``None``.
    """
    if tx.empty or splits.empty:
        return tx
    trade_day = pd.to_datetime(tx["date"]).dt.normalize()
    asset = pd.to_numeric(tx["asset_id"]).astype("int64")
    factor = pd.Series(1.0, index=tx.index, dtype="float64")
    for split_asset, split_day, ratio in zip(
        pd.to_numeric(splits["asset_id"]).astype("int64").tolist(),
        splits["date"].astype(str).tolist(),
        pd.to_numeric(splits["ratio"]).astype("float64").tolist(),
        strict=True,
    ):
        before = (asset == split_asset) & (trade_day < pd.Timestamp(split_day))
        factor = factor.where(~before, factor * ratio)
    if bool((factor == 1.0).all()):
        return tx
    adjusted = tx.copy()
    adjusted["quantity"] = pd.to_numeric(tx["quantity"]).astype("float64") * factor
    adjusted["price"] = pd.to_numeric(tx["price"]).astype("float64") / factor
    return adjusted


@dataclass(frozen=True, slots=True)
class Rescale:
    """A source's history no longer matches what we stored, by one factor.

    ``factor`` is stored / fetched over the rescaled days (80 after a 1:80
    split). ``ratio`` is that factor snapped to a split ratio, or ``None`` when
    it is not one -- a rescale nobody can explain. ``ex_date`` is the first day
    the source has after the last rescaled day.
    """

    factor: float
    ratio: float | None
    ex_date: str
    days: int


def detect_rescale(
    stored: Mapping[str, float],
    fetched: Mapping[str, float],
    *,
    tolerance: float = RESCALE_TOLERANCE,
    min_days: int = MIN_RESCALED_DAYS,
) -> Rescale | None:
    """Compare two date -> close maps; return the rescale, or ``None``.

    ``None`` when the overlap agrees, when fewer than ``min_days`` disagree
    (a bad print on one side), or when the disagreeing days do not share one
    factor -- a revised history is not a split, and is left to the normal
    replace-window path.
    """
    ratios = {
        day: stored[day] / fetched[day]
        for day in stored.keys() & fetched.keys()
        if stored[day] > 0 and fetched[day] > 0
    }
    off = {day: ratio for day, ratio in ratios.items() if abs(ratio - 1) > tolerance}
    if len(off) < min_days:
        return None
    factor = statistics.median(off.values())
    agreeing = [
        day for day, ratio in off.items() if abs(ratio / factor - 1) <= tolerance
    ]
    # Most of the disagreement has to be the one factor, or this is noise.
    if len(agreeing) < min_days or len(agreeing) < 0.8 * len(off):
        return None
    last_rescaled = max(agreeing)
    after = sorted(day for day in fetched if day > last_rescaled)
    if not after:
        return None
    return Rescale(
        factor=factor,
        ratio=split_ratio(factor),
        ex_date=after[0],
        days=len(agreeing),
    )


def split_ratio(factor: float, *, tolerance: float = RATIO_TOLERANCE) -> float | None:
    """Snap ``factor`` to ``p/q`` with a small ``q``, or ``None`` when none fits.

    A fraction is only tried for a small ``p`` (3:2, 5:4): any large factor is
    within tolerance of *some* thirds or quarters, which would make every
    unexplained rescale look like a split.
    """
    if factor <= 0:
        return None
    for denominator in _RATIO_DENOMINATORS:
        for value, invert in ((factor, False), (1 / factor, True)):
            numerator = round(value * denominator)
            if numerator <= 0 or (
                denominator > 1 and numerator > _MAX_FRACTION_NUMERATOR
            ):
                continue
            candidate = Fraction(numerator, denominator)
            if candidate == 1 or abs(value / float(candidate) - 1) > tolerance:
                continue
            return float(1 / candidate) if invert else float(candidate)
    return None
