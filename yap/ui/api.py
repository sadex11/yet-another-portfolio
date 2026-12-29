"""The single seam between the Streamlit UI and yap.core.

Every screen takes a ``ReadApi``. Production passes ``api_core.CoreApi`` (one
short-lived SQLite connection per call); tests pass ``tests/ui/fakes.FakeReadApi``.
No method takes a connection: connection lifetime is the adapter's business.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, Protocol, runtime_checkable

import pandas as pd

from yap.core.config import load_config

DISPLAY_CURRENCIES: tuple[str, str, str] = ("CZK", "EUR", "USD")


def display_currencies() -> tuple[str, ...]:
    """``[sync] display_currencies`` of the config; the first one is preselected."""
    configured = load_config().sync.display_currencies
    codes = dict.fromkeys(code.strip().upper() for code in configured)
    codes.pop("", None)
    return tuple(codes) or DISPLAY_CURRENCIES


def entry_currencies() -> tuple[str, ...]:
    """What a form offers: a trade's currency need not be one you display in."""
    return tuple(dict.fromkeys((*display_currencies(), *DISPLAY_CURRENCIES)))


class Delta(Protocol):
    """Change of a value series over an interval (core.metrics.intervals.Delta)."""

    start: float
    end: float
    value_change: float
    invested_change: float
    pnl_change: float
    pct: float | None


class ImportPreview(Protocol):
    """Dry-run result of parsing an uploaded statement (core.imports.ImportPreview)."""

    detected_format: str | None
    rows: pd.DataFrame
    parsed: int
    new: int
    duplicates: int
    errors: list[str]


class ImportReport(Protocol):
    """Result of actually importing an uploaded statement (core.imports.ImportReport)."""

    detected_format: str | None
    parsed: int
    inserted: int
    skipped: int
    errors: list[str]


class Staleness(Protocol):
    """Why the stored prices are behind the market (core.read_api.Staleness).

    ``expected`` is the business day freshness was measured against, and
    ``newest_close`` the newest day prices actually holds (None when empty).
    """

    reason: Literal["no_prices", "behind", "no_successful_run"]
    newest_close: date | None
    expected: date


class Returns(Protocol):
    """Time-aware return figures (core.read_api.Returns).

    ``twr_annualized_pct``/``xirr_annualized_pct`` are ``None`` under
    MIN_HISTORY_DAYS of history; ``dietz_pct``/``max_drawdown_pct`` are not."""

    dietz_pct: float | None
    twr_annualized_pct: float | None
    xirr_annualized_pct: float | None
    max_drawdown_pct: float | None
    days: int


@runtime_checkable
class ReadApi(Protocol):
    """Read and write operations the UI is allowed to perform."""

    def positions(
        self, *, as_of: date, display_ccy: str, asset_class: str | None = None
    ) -> pd.DataFrame:
        """core.metrics.positions.POSITION_COLUMNS, in this order:
        asset_id, asset_class, identifier, name, quantity, price_native,
        price_currency, price_date, value, net_invested, income, pnl, pnl_pct, weight.

        ``price_date`` is a ``YYYY-MM-DD`` string, ``pnl_pct`` is a fraction and
        NaN when net_invested <= 0, and ``weight`` sums to 1 over the rows
        returned (so it is per-class when ``asset_class`` is given)."""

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
        """date, key, value, net_invested, income_cum, pnl, is_snapshot. ``by`` is total|asset_class|asset."""

    def interval_delta(
        self, series: pd.DataFrame, *, interval: Any, as_of: date, column: str = "value"
    ) -> Delta:
        """Change of ``column`` over ``interval``, anchored on ``as_of``."""

    def returns(
        self,
        *,
        interval: Any,
        as_of: date,
        display_ccy: str,
        asset_class: str | None = None,
    ) -> Returns:
        """Dietz for ``interval``; XIRR/TWR-annualized over all history, or
        None under core.metrics.returns.MIN_HISTORY_DAYS days."""

    def growth_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        """date, key, index -- one chain-linked TWR index per key, each its
        own key starting at 100 on its own first day. ``by`` is
        total|asset_class|asset. A snapshot-tainted key's index is entirely
        NaN instead (a forward-filled snapshot close cannot support a daily
        chain-linked TWR curve)."""

    def drawdown_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        """date, key, drawdown_pct -- running peak-to-trough drop of each key's
        own TWR index, as a fraction. Same total|asset_class|asset grouping as
        growth_series. NaN for a snapshot-tainted key."""

    def xirr_trend(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        """date, key, xirr_pct -- expanding-window XIRR-to-date at every
        month-end for each key. Same total|asset_class|asset grouping as
        growth_series. Not gated by ``is_snapshot`` (no day-over-day chain
        dependency, same reasoning as ``Returns.xirr_annualized_pct``)."""

    def income_series(
        self, *, display_ccy: str, asset_class: str | None = None, freq: str = "M"
    ) -> pd.DataFrame:
        """date, key, income -- one row per period, ``key`` is always "total".

        Core's read_api.income_series exposes no ``by`` argument, so a
        per-asset split has to be derived from ``transactions`` or
        ``positions`` instead."""

    def price_series(
        self,
        *,
        asset_id: int,
        display_ccy: str,
        from_: date | None = None,
        to: date,
    ) -> pd.DataFrame:
        """core.read_api.PRICE_SERIES_COLUMNS:
        date, price, buy_quantity, buy_price, sell_quantity, sell_price.

        ``price`` is in the display currency; ``buy_price``/``sell_price`` are
        the native trade prices and are NaN on days without a trade. ``from_``
        is optional here and defaulted by CoreApi (core requires it)."""

    def transactions(
        self,
        *,
        asset_class: str | None = None,
        asset_id: int | None = None,
        **filters: Any,
    ) -> pd.DataFrame:
        """core.repositories.transactions.FETCH_COLUMNS plus the four expanded
        P2P fields: id, asset_id, asset_class, identifier, name, date, type,
        quantity, price, amount, currency, source, external_id, extra,
        imported_at, raw_type, loan_id, country, loan_status.

        ``amount`` is in the row's own ``currency`` -- never converted.
        ``extra`` stays the raw JSON string, because core.metrics.p2p re-reads
        it. Extra ``filters``: types, since, until."""

    def assets(self, *, asset_class: str | None = None) -> pd.DataFrame:
        """core.repositories.assets.fetch columns plus ``attrs``:
        id, asset_class, identifier, isin, name, currency, price_source,
        source_ref, extra, created_at, attrs (``extra`` parsed to a dict)."""

    def last_sync(self) -> pd.DataFrame:
        """core.repositories.sync_runs.LAST_RUN_COLUMNS: job, status,
        started_at, finished_at, rows_written, last_success_at, last_error."""

    def sync_version(self) -> str:
        """Opaque token that changes whenever stored data changes; the cache key."""

    def newest_close(self) -> date | None:
        """Return the newest day prices holds a close for, or None.

        This is the anchor a card should measure against: on a dense daily
        price grid closes are carried forward over weekends and holidays,
        so a 1D delta taken at "today" reads as zero until the evening sync
        lands. Pass ``as_of = min(today, newest_close)`` to measure the
        last real move instead."""

    def outdated_values(
        self, *, as_of: date, asset_class: str | None = None
    ) -> list[int]:
        """Asset ids of manually valued holdings bought or sold since their
        value was last entered, so that value and profit are wrong."""

    def staleness(self, today: date) -> Staleness | None:
        """Return why the prices are stale, or None when they are fresh.

        Freshness is measured against the previous business day, not today:
        today's close does not exist until this evening. Stale means either
        no close exists at all (``no_prices``), the newest close is older
        than the expected day (``behind``), or no prices sync has succeeded
        since then (``no_successful_run``)."""

    def is_stale(self, today: date) -> bool:
        """True when the backend's staleness() detects stale prices, which means
        either no close exists, the newest close predates the previous business day,
        or no price sync has succeeded since then."""

    def preview_import(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> ImportPreview: ...

    def import_file(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> ImportReport: ...

    def download_status(self, source: str) -> dict[str, Any]:
        """core.read_api.download_status: ``source``, ``running``,
        ``last_downloaded_at`` (UTC text or None) and ``latest`` (the newest
        download_runs row as a dict, or None)."""
        ...

    def confirm_download(self, run_id: int) -> ImportReport:
        """Back up the database and import a downloaded statement."""
        ...

    def add_trade(
        self,
        *,
        asset_class: str,
        identifier: str,
        date: date,
        tx_type: str,
        amount: float,
        currency: str,
        quantity: float | None = None,
        price: float | None = None,
        name: str | None = None,
        isin: str | None = None,
        price_source: str = "none",
        source_ref: str | None = None,
        extra: dict[str, Any] | None = None,
        asset_extra: dict[str, Any] | None = None,
    ) -> int:
        """Rows inserted. ``amount`` is the *gross, unsigned* cash amount --
        core.models.normalize_amount applies the sign for ``tx_type``.
        ``quantity`` is signed by the caller: positive BUY, negative SELL.
        ``extra`` lands on the transaction row; ``asset_extra`` (most
        importantly ``kind``) lands on the asset, and only takes effect when
        this call is the one that creates it."""

    def add_income(
        self,
        *,
        asset_class: str,
        identifier: str,
        date: date,
        tx_type: str,
        amount: float,
        currency: str,
        name: str | None = None,
        isin: str | None = None,
        price_source: str = "none",
        source_ref: str | None = None,
        extra: dict[str, Any] | None = None,
        asset_extra: dict[str, Any] | None = None,
    ) -> int: ...

    def add_value_snapshot(
        self,
        *,
        asset_class: str,
        identifier: str,
        date: date,
        value: float,
        currency: str,
        name: str | None = None,
        source_ref: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Price rows written (a second snapshot on one day replaces the first).

        ``extra`` (most importantly ``kind``) lands on the asset, and only
        takes effect when this call is the one that creates it."""

    def add_asset(
        self,
        *,
        asset_class: str,
        identifier: str,
        currency: str,
        isin: str | None = None,
        name: str | None = None,
        price_source: str = "none",
        source_ref: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """The asset id -- existing or newly created (core.models.NewAsset fields)."""

    def add_p2p_transaction(
        self,
        *,
        platform: str,
        date: date,
        raw_type: str,
        amount: float,
        currency: str = "EUR",
        loan_id: str | None = None,
        country: str | None = None,
        loan_status: str | None = None,
    ) -> int:
        """``raw_type`` is the platform's own name; core maps it to a TxType."""


def default_api() -> ReadApi:
    """The adapter the running app uses: core over the real database."""
    from yap.ui.api_core import CoreApi  # type: ignore[import-not-found]

    return CoreApi()
