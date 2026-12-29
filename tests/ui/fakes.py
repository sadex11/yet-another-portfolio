"""Synthetic, deterministic data behind the ReadApi protocol.

Nothing here touches a database, a file or the network. Values are stored in
CZK and divided by RATES[display_ccy] on the way out, so currency switching is
observable in tests without an FX table.

Every column list below is copied from yap.core (positions from
metrics/positions.py POSITION_COLUMNS, transactions from
repositories/transactions.py FETCH_COLUMNS + metrics/p2p.py EXTRA_FIELDS,
price_series from read_api.PRICE_SERIES_COLUMNS, last_sync from
repositories/sync_runs.py LAST_RUN_COLUMNS). Keep them identical: the whole
point of the fake is that a page written against it works against the real
read_api unchanged.
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

import pandas as pd

from yap.core.metrics.returns import MIN_HISTORY_DAYS
from yap.core.metrics.returns import drawdown_series as _drawdown_series_fn
from yap.ui.api import (
    Delta,
    ImportPreview,
    ImportReport,
    ReadApi,
    Returns,
    Staleness,
)

AS_OF = date(2026, 9, 10)
FIRST = date(2026, 6, 12)  # 90 days of history
RATES: dict[str, float] = {"CZK": 1.0, "EUR": 25.0, "USD": 22.0}

POSITION_COLUMNS = [
    "asset_id",
    "asset_class",
    "identifier",
    "name",
    "quantity",
    "price_native",
    "price_currency",
    "price_date",
    "value",
    "net_invested",
    "income",
    "pnl",
    "pnl_pct",
    "weight",
]
SERIES_COLUMNS = [
    "date",
    "key",
    "value",
    "net_invested",
    "income_cum",
    "pnl",
    "is_snapshot",
]
PRICE_SERIES_COLUMNS = [
    "date",
    "price",
    "buy_quantity",
    "buy_price",
    "sell_quantity",
    "sell_price",
]
INCOME_COLUMNS = ["date", "key", "income"]
ASSET_COLUMNS = [
    "id",
    "asset_class",
    "identifier",
    "isin",
    "name",
    "currency",
    "price_source",
    "source_ref",
    "extra",
    "created_at",
    "attrs",
]
SYNC_COLUMNS = [
    "job",
    "status",
    "started_at",
    "finished_at",
    "rows_written",
    "last_success_at",
    "last_error",
]
TX_COLUMNS = [
    "id",
    "asset_id",
    "asset_class",
    "identifier",
    "name",
    "date",
    "type",
    "quantity",
    "price",
    "amount",
    "currency",
    "source",
    "external_id",
    "extra",
    "imported_at",
    "raw_type",
    "loan_id",
    "country",
    "loan_status",
]

# asset_id, class, kind, identifier, name, quote ccy, qty, unit price (native),
# value in CZK, net invested in CZK, income in CZK, price_source override.
#
# The trailing `price_source` is `None` for every pre-existing row, which
# means "infer it the old way" (`"yfinance" if row[7] else "none"` in
# `assets()`, below). It is only set explicitly to tag a row's price_source
# independent of that inference -- specifically so a snapshot-priced fund can
# have a nonzero unit price without being inferred as `"yfinance"`.
_ASSETS: list[
    tuple[
        int,
        str,
        str | None,
        str,
        str,
        str,
        float,
        float,
        float,
        float,
        float,
        str | None,
    ]
] = [
    (
        1,
        "etf",
        None,
        "VWCE",
        "Vanguard FTSE All-World",
        "EUR",
        42.0,
        128.40,
        134_820.0,
        118_000.0,
        0.0,
        None,
    ),
    (
        2,
        "etf",
        None,
        "EUNL",
        "iShares Core MSCI World",
        "EUR",
        30.0,
        105.20,
        78_900.0,
        74_500.0,
        0.0,
        None,
    ),
    (
        3,
        "stock",
        None,
        "MSFT",
        "Microsoft",
        "USD",
        12.0,
        430.10,
        113_546.4,
        96_000.0,
        3_400.0,
        None,
    ),
    (
        4,
        "crypto",
        None,
        "BTC",
        "Bitcoin",
        "USD",
        0.15,
        68_000.0,
        224_400.0,
        150_000.0,
        0.0,
        None,
    ),
    (
        5,
        "bond",
        None,
        "PRAHA-2029",
        "Bond Praha 2029",
        "CZK",
        1.0,
        0.0,
        50_000.0,
        50_000.0,
        7_200.0,
        None,
    ),
    (
        6,
        "fund",
        "qualified",
        "FUND_HOUSE-ALL-STAR",
        "Fund House CR All-Star",
        "CZK",
        0.0,
        0.0,
        88_000.0,
        80_000.0,
        0.0,
        "none",
    ),
    (
        9,
        "fund",
        "pension",
        "DPS-SNAPSHOT-1",
        "DPS Snapshot Fund",
        "CZK",
        0.0,
        0.0,
        42_000.0,
        40_000.0,
        0.0,
        "snapshot",
    ),
    (
        7,
        "fund",
        "mutual",
        "XX0000000058",
        "Fund Shop Invest Akciovy",
        "CZK",
        1_200.0,
        3.15,
        3_780.0,
        3_300.0,
        0.0,
        None,
    ),
    (
        8,
        "p2p",
        None,
        "Lender A",
        "Lender A",
        "EUR",
        0.0,
        0.0,
        17_153.25,
        17_153.25,
        157.50,
        None,
    ),
]

_COUNTRIES = ["Latvia", "Poland", "Spain", "Kazakhstan"]

#: (platform raw_type, unified TxType, signed amount in the platform currency).
#: The TxType column is what core.metrics.p2p.categorize reads, so the mapping
#: has to be the real one from core/ledger.py: INVESTMENT -> BUY,
#: REPAYMENT_PRINCIPAL -> PRINCIPAL_REPAYMENT, REPAYMENT_INTEREST -> INTEREST,
#: DEPOSIT -> DEPOSIT. Collapsing them all onto INTEREST would silently make
#: outstanding principal monotonic and idle cash wrong.
_P2P_TYPES: list[tuple[str, str, float]] = [
    ("INVESTMENT", "BUY", -50.0),
    ("REPAYMENT_PRINCIPAL", "PRINCIPAL_REPAYMENT", 40.0),
    ("REPAYMENT_INTEREST", "INTEREST", 1.25),
    ("DEPOSIT", "DEPOSIT", 100.0),
]
#: core.metrics.p2p.ACTIVE_LOAN_STATUS, compared case-insensitively.
_ACTIVE_STATUS = "CURRENT"


@dataclass
class FakeDelta:
    """Mirrors core.metrics.intervals.Delta; ``pct`` is a fraction, not a percent."""

    start: float
    end: float
    value_change: float
    invested_change: float
    pnl_change: float
    pct: float | None


@dataclass
class FakeReturns:
    """Mirrors core.read_api.Returns."""

    dietz_pct: float | None
    twr_annualized_pct: float | None
    xirr_annualized_pct: float | None
    max_drawdown_pct: float | None
    days: int


@dataclass
class FakePreview:
    detected_format: str | None
    rows: pd.DataFrame
    parsed: int
    new: int
    duplicates: int
    errors: list[str]


@dataclass
class FakeReport:
    detected_format: str | None
    parsed: int
    inserted: int
    skipped: int
    errors: list[str]


@dataclass
class FakeStaleness:
    """Mirrors core.read_api.Staleness: why the stored prices are behind the market."""

    reason: Literal["no_prices", "behind", "no_successful_run"]
    newest_close: date | None
    expected: date


@dataclass
class FakeReadApi:
    """A ReadApi over synthetic frames."""

    empty: bool = False
    stale: bool = False
    failed: bool = False
    raise_missing_fx: Exception | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    #: ``source -> download_status`` overrides; a missing source has never run.
    downloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    _writes: int = 0

    # ---------------------------------------------------------------- reads

    def positions(
        self, *, as_of: date, display_ccy: str, asset_class: str | None = None
    ) -> pd.DataFrame:
        if self.raise_missing_fx is not None:
            raise self.raise_missing_fx
        if self.empty:
            return _empty(POSITION_COLUMNS)
        rate = RATES[display_ccy]
        rows = [row for row in _ASSETS if asset_class in (None, row[1])]
        # core.metrics.positions normalises weight over the rows it returns.
        total = sum(row[8] for row in rows) / rate
        frame = pd.DataFrame(
            [
                {
                    "asset_id": row[0],
                    "asset_class": row[1],
                    "identifier": row[3],
                    "name": row[4],
                    "quantity": row[6],
                    "price_native": row[7],
                    "price_currency": row[5],
                    "price_date": AS_OF.isoformat(),
                    "value": row[8] / rate,
                    "net_invested": row[9] / rate,
                    "income": row[10] / rate,
                }
                for row in rows
            ],
            columns=POSITION_COLUMNS,
        )
        frame["pnl"] = frame["value"] - frame["net_invested"] + frame["income"]
        # A fraction, NaN when nothing was invested -- as in core.
        frame["pnl_pct"] = frame["pnl"].where(frame["net_invested"] > 0) / frame[
            "net_invested"
        ].where(frame["net_invested"] > 0)
        frame["weight"] = frame["value"] / total if total else 0.0
        return frame

    def value_series(
        self,
        *,
        display_ccy: str,
        asset_class: str | None = None,
        asset_id: int | None = None,
        from_: date | None = None,
        to: date,
        by: str = "total",
    ) -> pd.DataFrame:
        if self.empty:
            return _empty(SERIES_COLUMNS)
        rate = RATES[display_ccy]
        rows = [
            row
            for row in _ASSETS
            if asset_class in (None, row[1]) and asset_id in (None, row[0])
        ]
        grid = pd.date_range(from_ or FIRST, to, freq="D")
        ramp = pd.Series(range(len(grid)), dtype="float64") / max(len(grid) - 1, 1)
        frames = []
        for row in rows:
            key = {"total": "total", "asset_class": row[1], "asset": row[0]}[by]
            value = row[8] / rate * (0.85 + 0.15 * ramp)
            invested = row[9] / rate * (0.90 + 0.10 * ramp)
            income = row[10] / rate * ramp
            frames.append(
                pd.DataFrame(
                    {
                        "date": grid,
                        "key": key,
                        "value": value.to_numpy(),
                        "net_invested": invested.to_numpy(),
                        "income_cum": income.to_numpy(),
                        # Summed per (date, key) below, then reduced to a bool
                        # the same way core.metrics.series.snapshot_keys() does
                        # it: any member of the key is snapshot-priced -> True.
                        "is_snapshot_count": int(_price_source(row) == "snapshot"),
                    }
                )
            )
        combined = pd.concat(frames, ignore_index=True)
        grouped = combined.groupby(["date", "key"], as_index=False, sort=True).sum()
        grouped["pnl"] = (
            grouped["value"] - grouped["net_invested"] + grouped["income_cum"]
        )
        grouped["is_snapshot"] = grouped["is_snapshot_count"] > 0
        return grouped[SERIES_COLUMNS]

    def interval_delta(
        self, series: pd.DataFrame, *, interval: Any, as_of: date, column: str = "value"
    ) -> Delta:
        if series.empty:
            return FakeDelta(0.0, 0.0, 0.0, 0.0, 0.0, None)
        # Mirrors the real core.metrics.intervals.interval_delta()'s contract:
        # one frame is one series. Silently folding a multi-key frame by date
        # here (as this fake once did) let a caller pass a two-key split
        # series through unnoticed -- the real adapter raises instead, so the
        # fake must too, or a caller-side bug like that hides behind this test
        # double forever.
        if "key" in series.columns and int(series["key"].nunique()) > 1:
            raise ValueError("interval_delta measures one series; filter by key first")
        frame = series.groupby("date", as_index=False, sort=True).sum(numeric_only=True)
        ref = _ref_date(as_of, str(getattr(interval, "value", interval)))
        window = frame if ref is None else frame[frame["date"] >= pd.Timestamp(ref)]
        start_row = window.iloc[0] if not window.empty else frame.iloc[0]
        end_row = frame.iloc[-1]
        start = float(start_row[column])
        end = float(end_row[column])
        return FakeDelta(
            start=start,
            end=end,
            value_change=end - start,
            invested_change=float(end_row["net_invested"] - start_row["net_invested"]),
            pnl_change=float(end_row["pnl"] - start_row["pnl"]),
            # core.metrics.intervals.Delta.pct = value_change / abs(start): a fraction.
            pct=(end - start) / abs(start) if start else None,
        )

    def returns(
        self,
        *,
        interval: Any,
        as_of: date,
        display_ccy: str,
        asset_class: str | None = None,
    ) -> Returns:
        if self.empty:
            return FakeReturns(None, None, None, None, 0)
        rows = [row for row in _ASSETS if asset_class in (None, row[1])]
        rate = RATES[display_ccy]
        value = sum(row[8] for row in rows) / rate
        invested = sum(row[9] for row in rows) / rate
        # Deterministic, plausible synthetic figures -- not a real Dietz/XIRR
        # computation, matching this fake's existing style (value_series is
        # also a synthetic ramp, not a real valuation pipeline).
        gain_fraction = (value - invested) / invested if invested else None
        days = (AS_OF - FIRST).days
        return FakeReturns(
            dietz_pct=gain_fraction,
            twr_annualized_pct=(
                gain_fraction * (365.0 / max(days, 1))
                if gain_fraction is not None and days >= 90
                else None
            ),
            xirr_annualized_pct=(
                gain_fraction * (365.0 / max(days, 1)) * 0.95
                if gain_fraction is not None and days >= 90
                else None
            ),
            max_drawdown_pct=-0.05,
            days=days,
        )

    def growth_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        if self.empty:
            return _empty(["date", "key", "index"])
        rows = [row for row in _ASSETS if asset_class in (None, row[1])]
        grid = pd.date_range(FIRST, to, freq="D")
        ramp = pd.Series(range(len(grid)), dtype="float64") / max(len(grid) - 1, 1)
        key_set: set[str | int] = {_growth_key(by, row) for row in rows}
        keys = sorted(key_set, key=str)
        frames = [
            pd.DataFrame(
                {"date": grid, "key": key, "index": (100.0 + 8.0 * ramp).to_numpy()}
            )
            for key in keys
        ]
        return (
            pd.concat(frames, ignore_index=True)
            if frames
            else _empty(["date", "key", "index"])
        )

    def drawdown_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        if self.empty:
            return _empty(["date", "key", "drawdown_pct"])
        rows = [row for row in _ASSETS if asset_class in (None, row[1])]
        grid = pd.date_range(FIRST, to, freq="D")
        ramp = pd.Series(range(len(grid)), dtype="float64") / max(len(grid) - 1, 1)
        index = (100.0 + 8.0 * ramp).rename("index")
        dd_values = _drawdown_series_fn(index).to_numpy()
        key_set: set[str | int] = {_growth_key(by, row) for row in rows}
        keys = sorted(key_set, key=str)
        frames = [
            pd.DataFrame({"date": grid, "key": key, "drawdown_pct": dd_values})
            for key in keys
        ]
        return (
            pd.concat(frames, ignore_index=True)
            if frames
            else _empty(["date", "key", "drawdown_pct"])
        )

    def xirr_trend(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        """One row per synthetic calendar month-end between FIRST and ``to``,
        skipping any month-end under MIN_HISTORY_DAYS of FIRST -- mirrors the
        real gating contract. Not gated by is_snapshot (see core.metrics.
        returns.xirr_trend's own docstring): a fake has no such gate either.
        """
        if self.empty:
            return _empty(["date", "key", "xirr_pct"])
        rows = [row for row in _ASSETS if asset_class in (None, row[1])]
        first_ts = pd.Timestamp(FIRST)
        # Mirror core.metrics.returns.xirr_trend()'s own grouping: one point
        # per calendar month's LAST actual day, which for the series' final,
        # still-open month is `to` itself, not that month's calendar end.
        grid = pd.date_range(FIRST, to, freq="D")
        months = pd.Series(grid).dt.to_period("M")
        eligible = [
            month_dates.iloc[-1]
            for _, month_dates in pd.Series(grid).groupby(months, sort=True)
            if (month_dates.iloc[-1] - first_ts).days >= MIN_HISTORY_DAYS
        ]
        if not eligible:
            return _empty(["date", "key", "xirr_pct"])

        key_set: set[str | int] = {_growth_key(by, row) for row in rows}
        keys = sorted(key_set, key=str)
        frames = []
        for key in keys:
            key_rows = [row for row in rows if _growth_key(by, row) == key]
            invested = sum(row[9] for row in key_rows)
            value = sum(row[8] for row in key_rows)
            if not invested:
                continue
            # Deterministic, plausible synthetic figures -- not a real XIRR
            # solve, matching returns()'s own fake-figure style: the same
            # whole-history gain fraction, annualized against each
            # month-end's own elapsed days rather than a fixed span.
            gain_fraction = (value - invested) / invested
            xirr_values = [
                gain_fraction * (365.0 / (d - first_ts).days) * 0.95 for d in eligible
            ]
            frames.append(
                pd.DataFrame({"date": eligible, "key": key, "xirr_pct": xirr_values})
            )
        return (
            pd.concat(frames, ignore_index=True)
            if frames
            else _empty(["date", "key", "xirr_pct"])
        )

    def income_series(
        self, *, display_ccy: str, asset_class: str | None = None, freq: str = "M"
    ) -> pd.DataFrame:
        """date, key, income -- core's read_api has no `by`, so key is always "total"."""
        if self.empty:
            return _empty(INCOME_COLUMNS)
        rate = RATES[display_ccy]
        periods = pd.date_range(
            end=pd.Timestamp(AS_OF).to_period("M").to_timestamp(), periods=6, freq="MS"
        )
        total = sum(
            row[10] for row in _ASSETS if row[10] > 0 and asset_class in (None, row[1])
        )
        return pd.DataFrame(
            [
                {
                    "date": period,
                    "key": "total",
                    "income": total / 6 * (0.8 + 0.05 * index) / rate,
                }
                for index, period in enumerate(periods, start=1)
            ],
            columns=INCOME_COLUMNS,
        )

    def price_series(
        self,
        *,
        asset_id: int,
        display_ccy: str,
        from_: date | None = None,
        to: date,
    ) -> pd.DataFrame:
        row = next((item for item in _ASSETS if item[0] == asset_id), None)
        if self.empty or row is None or row[7] == 0.0:
            return _empty(PRICE_SERIES_COLUMNS)
        grid = pd.date_range(from_ or FIRST, to, freq="D")
        ramp = pd.Series(range(len(grid)), dtype="float64") / max(len(grid) - 1, 1)
        native = row[7] * (0.9 + 0.1 * ramp)
        native_to_czk = RATES[row[5]]
        nan = float("nan")
        frame = pd.DataFrame(
            {
                # core converts the price line to the display currency ...
                "date": grid,
                "price": (native * native_to_czk / RATES[display_ccy]).to_numpy(),
                "buy_quantity": pd.Series([nan] * len(grid)),
                "buy_price": pd.Series([nan] * len(grid)),
                "sell_quantity": pd.Series([nan] * len(grid)),
                "sell_price": pd.Series([nan] * len(grid)),
            },
            columns=PRICE_SERIES_COLUMNS,
        )
        # ... but leaves the trade markers at their native trade price.
        frame.loc[5, ["buy_quantity", "buy_price"]] = [
            row[6] / 2,
            float(native.iloc[5]),
        ]
        frame.loc[60, ["sell_quantity", "sell_price"]] = [
            -row[6] / 4,
            float(native.iloc[60]),
        ]
        return frame

    def transactions(
        self,
        *,
        asset_class: str | None = None,
        asset_id: int | None = None,
        **filters: Any,
    ) -> pd.DataFrame:
        if self.empty:
            return _empty(TX_COLUMNS)
        rows: list[dict[str, Any]] = []
        counter = 0
        for row in _ASSETS:
            if asset_class not in (None, row[1]) or asset_id not in (None, row[0]):
                continue
            if row[1] == "p2p":
                for index in range(20):
                    counter += 1
                    raw_type, tx_type, amount = _P2P_TYPES[index % len(_P2P_TYPES)]
                    loan = raw_type != "DEPOSIT"
                    rows.append(
                        _tx_row(
                            counter,
                            row,
                            date=pd.Timestamp(AS_OF) - pd.Timedelta(days=index * 4),
                            type=tx_type,
                            quantity=None,
                            price=None,
                            amount=amount,
                            raw_type=raw_type,
                            loan_id=f"L{1000 + index % 7}" if loan else None,
                            country=(
                                _COUNTRIES[index % len(_COUNTRIES)] if loan else None
                            ),
                            loan_status=_ACTIVE_STATUS if loan else None,
                        )
                    )
                continue
            for index, kind in enumerate(("BUY", "BUY", "SELL")):
                counter += 1
                quantity = row[6] / 2 if kind == "BUY" else -row[6] / 4
                price = row[7] or row[9] / max(row[6], 1.0)
                rows.append(
                    _tx_row(
                        counter,
                        row,
                        date=pd.Timestamp(AS_OF) - pd.Timedelta(days=30 * index + 3),
                        type=kind,
                        quantity=quantity,
                        price=price,
                        amount=-quantity * price,
                    )
                )
            if row[10] > 0:
                counter += 1
                rows.append(
                    _tx_row(
                        counter,
                        row,
                        date=pd.Timestamp(AS_OF) - pd.Timedelta(days=10),
                        type="DIVIDEND" if row[1] == "stock" else "INTEREST",
                        quantity=None,
                        price=None,
                        amount=row[10] / RATES[row[5]],
                    )
                )
        return pd.DataFrame(rows, columns=TX_COLUMNS)

    def assets(self, *, asset_class: str | None = None) -> pd.DataFrame:
        if self.empty:
            return _empty(ASSET_COLUMNS)
        rows = []
        for row in _ASSETS:
            if asset_class not in (None, row[1]):
                continue
            attrs: dict[str, Any] = {}
            if row[2] is not None:
                attrs["kind"] = row[2]
            if row[1] == "bond":
                attrs.update(
                    {"interest_rate": 7.2, "due_date": "2029-03-31", "status": "active"}
                )
            rows.append(
                {
                    "id": row[0],
                    "asset_class": row[1],
                    "identifier": row[3],
                    "isin": row[3] if row[2] == "mutual" else None,
                    "name": row[4],
                    "currency": row[5],
                    "price_source": _price_source(row),
                    "source_ref": None,
                    "extra": json.dumps(attrs),
                    "created_at": "2026-06-12T00:00:00",
                    "attrs": attrs,
                }
            )
        return pd.DataFrame(rows, columns=ASSET_COLUMNS)

    def last_sync(self) -> pd.DataFrame:
        """One row per job, core.repositories.sync_runs.LAST_RUN_COLUMNS."""
        if self.empty:
            return _empty(SYNC_COLUMNS)
        stamp = datetime(2026, 9, 10, 18, 30)
        if self.stale:
            stamp = datetime(2026, 9, 7, 18, 30)
        status = "failed" if self.failed else "success"
        error = "justetf timeout" if self.failed else None

        def _run(job: str, job_status: str, job_error: str | None) -> dict[str, Any]:
            return {
                "job": job,
                "status": job_status,
                "started_at": stamp - timedelta(minutes=2),
                "finished_at": stamp,
                "rows_written": 0 if job_status == "failed" else 42,
                "last_success_at": stamp,
                "last_error": job_error,
            }

        return pd.DataFrame(
            [_run("fx", "success", None), _run("prices", status, error)],
            columns=SYNC_COLUMNS,
        )

    def sync_version(self) -> str:
        return f"fake:{int(self.empty)}:{self._writes}"

    def newest_close(self) -> date | None:
        """Return the newest day prices holds a close for, or None."""
        if self.empty:
            return None
        return AS_OF

    def outdated_values(
        self, *, as_of: date, asset_class: str | None = None
    ) -> list[int]:
        return []

    def staleness(self, today: date) -> Staleness | None:
        """Return why the prices are stale, or None when they are fresh."""
        if self.empty:
            return FakeStaleness(reason="no_prices", newest_close=None, expected=today)
        if self.stale:
            return FakeStaleness(
                reason="behind",
                newest_close=date(2026, 9, 7),
                expected=date(2026, 9, 9),
            )
        # Fresh: newest_close is the expected business day
        return None

    def is_stale(self, today: date) -> bool:
        return self.stale

    def preview_import(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> ImportPreview:
        self.calls.append(
            ("preview_import", {"filename": filename, "hint": platform_hint})
        )
        # core.imports.PREVIEW_COLUMNS, in order.
        rows = pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-02")],
                "identifier": ["Lender A", "Lender A"],
                "type": ["BUY", "INTEREST"],
                "quantity": [None, None],
                "amount": [-50.0, 1.25],
                "currency": ["EUR", "EUR"],
                "external_id": ["lender_a:1", "lender_a:2"],
                "status": ["new", "duplicate"],
            }
        )
        return FakePreview(
            detected_format=platform_hint or "lender_a",
            rows=rows,
            parsed=2,
            new=1,
            duplicates=1,
            errors=[],
        )

    def download_status(self, source: str) -> dict[str, Any]:
        """core.read_api.download_status's shape."""
        return self.downloads.get(
            source,
            {
                "source": source,
                "running": False,
                "last_downloaded_at": None,
                "latest": None,
            },
        )

    # --------------------------------------------------------------- writes

    def confirm_download(self, run_id: int) -> ImportReport:
        self._record("confirm_download", {"run_id": run_id})
        return FakeReport(
            detected_format="broker_x", parsed=19, inserted=10, skipped=9, errors=[]
        )

    def import_file(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> ImportReport:
        self._record("import_file", {"filename": filename, "hint": platform_hint})
        return FakeReport(
            detected_format=platform_hint or "lender_a",
            parsed=2,
            inserted=1,
            skipped=1,
            errors=[],
        )

    def add_trade(self, **kwargs: Any) -> int:
        self._record("add_trade", kwargs)
        return 1

    def add_income(self, **kwargs: Any) -> int:
        self._record("add_income", kwargs)
        return 1

    def add_value_snapshot(self, **kwargs: Any) -> int:
        self._record("add_value_snapshot", kwargs)
        return 1

    def add_asset(self, **kwargs: Any) -> int:
        self._record("add_asset", kwargs)
        return 99

    def add_p2p_transaction(self, **kwargs: Any) -> int:
        self._record("add_p2p_transaction", kwargs)
        return 1

    def _record(self, name: str, payload: dict[str, Any]) -> None:
        self.calls.append((name, payload))
        self._writes += 1


# Mypy conformance check: FakeReadApi satisfies the ReadApi protocol.
_api_conformance: ReadApi = FakeReadApi()


def _tx_row(
    counter: int,
    asset: tuple[Any, ...],
    *,
    date: pd.Timestamp,
    type: str,
    quantity: float | None,
    price: float | None,
    amount: float,
    raw_type: str | None = None,
    loan_id: str | None = None,
    country: str | None = None,
    loan_status: str | None = None,
) -> dict[str, Any]:
    """One row shaped exactly like repositories.transactions.fetch + expand_extra.

    `extra` stays the raw JSON string: core.metrics.p2p.normalize re-parses it
    and would otherwise blank the four platform columns.
    """
    extra = {
        "raw_type": raw_type,
        "loan_id": loan_id,
        "country": country,
        "loan_status": loan_status,
    }
    return {
        "id": counter,
        "asset_id": asset[0],
        "asset_class": asset[1],
        "identifier": asset[3],
        "name": asset[4],
        "date": date,
        "type": type,
        "quantity": quantity,
        "price": price,
        "amount": amount,
        "currency": asset[5],
        "source": "fake",
        "external_id": f"fake:{counter}",
        "extra": json.dumps(extra),
        "imported_at": "2026-09-10T18:30:00",
        **extra,
    }


def _price_source(row: tuple[Any, ...]) -> str:
    """The row's ``price_source`` value: an explicit override (``row[11]``)
    when tagged, else the old inference from whether it has a nonzero unit
    price. Shared by ``assets()`` and ``value_series()`` so both agree on
    which rows are snapshot-priced."""
    override = row[11]
    if override is not None:
        return str(override)
    return "yfinance" if row[7] else "none"


def _growth_key(by: str, row: tuple[Any, ...]) -> str | int:
    """Same total|asset_class|asset grouping key value_series uses, typed so
    the growth_series set/sort over mixed str/int keys satisfies mypy."""
    if by == "asset_class":
        return str(row[1])
    if by == "asset":
        return int(row[0])
    return "total"


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})


def _ref_date(as_of: date, interval: str) -> date | None:
    """Mirror of core.metrics.intervals.ref_date -- ALL has no anchor."""
    if interval == "1D":
        return as_of - timedelta(days=1)
    if interval == "1W":
        return as_of - timedelta(days=7)
    if interval == "1M":
        year = as_of.year - 1 if as_of.month == 1 else as_of.year
        month = 12 if as_of.month == 1 else as_of.month - 1
        return date(year, month, min(as_of.day, calendar.monthrange(year, month)[1]))
    if interval == "YTD":
        return date(as_of.year - 1, 12, 31)
    if interval == "1Y":
        year = as_of.year - 1
        return date(
            year, as_of.month, min(as_of.day, calendar.monthrange(year, as_of.month)[1])
        )
    return None
