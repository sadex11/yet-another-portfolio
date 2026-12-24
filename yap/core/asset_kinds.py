"""Canonical values written to ``assets.extra["kind"]``, by asset class.

These are the only ``kind`` strings any importer or migration should write --
import the named constant rather than a bare string literal, so a new kind
cannot be introduced without landing in ``KINDS_BY_ASSET_CLASS`` too.

Adding a new kind here does not, by itself, make its assets appear anywhere:
a page in ``yap/ui/classes.py`` (an ``AssetClassConfig``) must also
claim it, or every asset carrying that kind becomes invisible on all of that
class's pages. It still counts in dashboard totals via ``read_api.positions``
(which is not filtered by kind), which is what makes the gap so easy to
miss: the headline numbers look right while the detail page silently drops
the asset. ``tests/ui/test_classes.py::test_every_known_kind_is_claimed``
checks, off these constants, that no kind falls into that gap.
"""

from __future__ import annotations

FUND_KIND_QUALIFIED = "qualified"
FUND_KIND_MUTUAL = "mutual"
#: A fund with no unit price: its value is recorded as snapshots.
FUND_KIND_SNAPSHOT = "snapshot"

#: The core's own. Connectors add more through ``[portfolio] fund_kinds``; the
#: Funds page shows every kind except ``mutual``.
FUND_KINDS = (FUND_KIND_QUALIFIED, FUND_KIND_MUTUAL, FUND_KIND_SNAPSHOT)

CRYPTO_KIND_EXCHANGE_CASH = "exchange_cash"

CRYPTO_KINDS = (CRYPTO_KIND_EXCHANGE_CASH,)

KINDS_BY_ASSET_CLASS: dict[str, tuple[str, ...]] = {
    "fund": FUND_KINDS,
    "crypto": CRYPTO_KINDS,
}
