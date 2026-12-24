"""Czech National Bank yearly rate table, used when Frankfurter is unreachable.

The published table is CZK-based: each column header is ``"<multiplier> <CODE>"``
and each cell is the CZK price of ``multiplier`` units, written with a decimal
comma. ``fx_rates`` is EUR-base, so every row is re-expressed as

    rate(quote) = czk_per["EUR"] / czk_per[quote]

with ``czk_per["CZK"] == 1.0``. CNB and the ECB publish at slightly different
cut-offs, so this source is a fallback for whole days Frankfurter could not
serve, never a per-currency top-up of the same day.

One request per calendar year (``?rok=YYYY``) covers the whole window.

A missing day is normal (weekends, Czech holidays) and a missing *year* is not,
so the parser distinguishes the two. Anything that is not the table -- an error
page, a redirect, a header with no currency columns, a repeated code, a ``CZK``
column that would shadow the anchor -- is a :exc:`ValueError` rather than an
empty list, because a fallback that silently yields nothing is worse than one
that fails.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from yap.core.models import FxRate
from yap.core.sources.base import Fetch, SourceCtx

YEAR_URL = (
    "https://www.cnb.cz/cs/financni-trhy/devizovy-trh/"
    "kurzy-devizoveho-trhu/kurzy-devizoveho-trhu/rok.txt"
)
SOURCE_NAME = "cnb"


def _to_float(cell: str) -> float | None:
    """Parse one CNB cell (decimal comma, possibly padded); ``None`` when unusable."""
    text = cell.strip().replace("\xa0", "").replace(" ", "").replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_cnb_year(text: str) -> list[FxRate]:
    """Parse one ``rok.txt`` body into EUR-base rates (CZK included), sorted.

    A blank body is an empty list. A row whose shape, date or EUR cell cannot be
    read is skipped -- one bad day must not lose the year. A header that cannot
    be read, carries no currency columns, repeats a code or declares ``CZK``
    raises :exc:`ValueError`: the feed changed, and guessing would corrupt rates.
    Rows are sorted by ``(date, quote)`` so output never depends on feed order.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    header = lines[0].split("|")
    columns: list[tuple[str, float]] = []
    seen: set[str] = set()
    for cell in header[1:]:
        parts = cell.split()
        if len(parts) != 2:
            raise ValueError(f"unexpected CNB column header: {cell!r}")
        multiplier = _to_float(parts[0])
        if multiplier is None or multiplier <= 0:
            raise ValueError(f"unexpected CNB column multiplier: {cell!r}")
        code = parts[1].upper()
        if code == "CZK":
            raise ValueError("CNB column CZK would shadow the table's own currency")
        if code in seen:
            raise ValueError(f"duplicate CNB column code: {code}")
        seen.add(code)
        columns.append((code, multiplier))
    if not columns:
        # An error page or a redirect has no pipes, so every row would fail the
        # column-count check and the whole year would look like a quiet holiday.
        raise ValueError("CNB response is not the rok.txt table")

    rates: list[FxRate] = []
    for line in lines[1:]:
        cells = line.split("|")
        if len(cells) != len(header):
            continue
        try:
            day = datetime.strptime(cells[0].strip(), "%d.%m.%Y").date().isoformat()
        except ValueError:
            continue

        czk_per: dict[str, float] = {"CZK": 1.0}
        for (code, multiplier), cell in zip(columns, cells[1:], strict=True):
            value = _to_float(cell)
            if value is None or value <= 0:
                continue
            czk_per[code] = value / multiplier

        czk_per_eur = czk_per.get("EUR")
        if not czk_per_eur:
            continue
        for code, per_unit in sorted(czk_per.items()):
            if code == "EUR":
                continue
            rates.append(
                FxRate(
                    date=day,
                    base="EUR",
                    quote=code,
                    rate=czk_per_eur / per_unit,
                    source=SOURCE_NAME,
                )
            )
    rates.sort(key=lambda r: (r.date, r.quote))
    return rates


@dataclass(frozen=True)
class CnbSource:
    """Fallback FX source. One request per calendar year in the window.

    Frozen (and so hashable) for the same reason as ``FrankfurterSource``: the
    sync jobs hold one as a dataclass field default, which bans a mutable one.
    """

    #: Not a dataclass field: the job name is fixed, and an unannotated class
    #: attribute is what keeps the frozen class assignable to ``FxSource``.
    name = SOURCE_NAME

    fetch: Fetch | None = None

    async def range(
        self, base: str, quotes: Sequence[str], start: str, end: str, ctx: SourceCtx
    ) -> list[FxRate]:
        base = base.upper()
        if base != "EUR":
            raise ValueError(f"CNB only serves EUR-base rates, not {base}")
        wanted = {q.upper() for q in quotes if q.upper() != base}
        if not wanted:
            return []
        fetch = self.fetch if self.fetch is not None else ctx.fetch
        rates: list[FxRate] = []
        for year in range(int(start[:4]), int(end[:4]) + 1):
            async with ctx.limits.sem(SOURCE_NAME):
                body = await fetch(
                    ctx.session, "GET", YEAR_URL, params={"rok": str(year)}
                )
            rates.extend(
                rate
                for rate in parse_cnb_year(body)
                if rate.quote in wanted and start <= rate.date <= end
            )
        return rates
