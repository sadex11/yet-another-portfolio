"""The production ReadApi: core over the real database.

One short-lived connection per call. SQLite is in WAL mode and the sync CLI
writes from another process, so the UI must never hold a connection open
across a rerun.

This module is also the only translator between the two vocabularies: the UI
passes datetime.date objects and plain strings, core wants ISO strings and
AssetClass/TxType/PriceSource members. Nothing above this file knows that.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal, TypeVar

import pandas as pd

from yap.core import read_api
from yap.core.config import load_config
from yap.core.db.connection import connect, db_path
from yap.core.models import AssetClass, NewAsset, PriceSource, TxType
from yap.ui import api as ui_api

T = TypeVar("T")


def _iso(value: date | None) -> str | None:
    return None if value is None else value.isoformat()


def _klass(value: str | None) -> AssetClass | None:
    return None if value is None else AssetClass(value)


@dataclass(frozen=True)
class _Staleness:
    """Adapts core.read_api.Staleness to the UI Protocol with date objects."""

    reason: Literal["no_prices", "behind", "no_successful_run"]
    newest_close: date | None
    expected: date


def _open() -> sqlite3.Connection:
    """The database the command line uses too: ``$YAP_DB``, then ``[db] path``."""
    return connect(db_path(load_config().db_path))


class CoreApi:
    """Adapter implementing yap.ui.api.ReadApi."""

    def _call(self, function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        conn: sqlite3.Connection = _open()
        try:
            return function(conn, *args, **kwargs)
        finally:
            conn.close()

    # ---------------------------------------------------------------- reads

    def positions(
        self, *, as_of: date, display_ccy: str, asset_class: str | None = None
    ) -> pd.DataFrame:
        return self._call(
            read_api.positions,
            as_of=as_of.isoformat(),
            display_ccy=display_ccy,
            asset_class=_klass(asset_class),
        )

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
        return self._call(
            read_api.value_series,
            display_ccy=display_ccy,
            asset_class=_klass(asset_class),
            asset_id=asset_id,
            from_=_iso(from_),
            to=to.isoformat(),
            by=by,
        )

    def interval_delta(
        self, series: pd.DataFrame, *, interval: Any, as_of: date, column: str = "value"
    ) -> Any:
        # Pure: no database access.
        return read_api.interval_delta(
            series, interval=interval, as_of=as_of, column=column
        )

    def returns(
        self,
        *,
        interval: Any,
        as_of: date,
        display_ccy: str,
        asset_class: str | None = None,
    ) -> Any:
        return self._call(
            read_api.returns,
            interval=interval,
            as_of=as_of.isoformat(),
            display_ccy=display_ccy,
            asset_class=_klass(asset_class),
        )

    def growth_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        return self._call(
            read_api.growth_series,
            display_ccy=display_ccy,
            to=to.isoformat(),
            asset_class=_klass(asset_class),
            by=by,
        )

    def drawdown_series(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        return self._call(
            read_api.drawdown_series,
            display_ccy=display_ccy,
            to=to.isoformat(),
            asset_class=_klass(asset_class),
            by=by,
        )

    def xirr_trend(
        self,
        *,
        display_ccy: str,
        to: date,
        asset_class: str | None = None,
        by: str = "total",
    ) -> pd.DataFrame:
        return self._call(
            read_api.xirr_trend,
            display_ccy=display_ccy,
            to=to.isoformat(),
            asset_class=_klass(asset_class),
            by=by,
        )

    def income_series(
        self, *, display_ccy: str, asset_class: str | None = None, freq: str = "M"
    ) -> pd.DataFrame:
        return self._call(
            read_api.income_series,
            display_ccy=display_ccy,
            asset_class=_klass(asset_class),
            freq=freq,
        )

    def price_series(
        self, *, asset_id: int, display_ccy: str, from_: date | None = None, to: date
    ) -> pd.DataFrame:
        """core.read_api.price_series requires from_; default it here."""
        conn = _open()
        try:
            start = (
                from_ or self._first_trade(conn, asset_id) or (to - timedelta(days=365))
            )
            return read_api.price_series(
                conn,
                asset_id=asset_id,
                display_ccy=display_ccy,
                from_=start.isoformat(),
                to=to.isoformat(),
            )
        finally:
            conn.close()

    @staticmethod
    def _first_trade(conn: sqlite3.Connection, asset_id: int) -> date | None:
        frame = read_api.transactions(conn, asset_id=asset_id)
        if frame.empty:
            return None
        return pd.to_datetime(frame["date"]).min().date()

    def transactions(
        self,
        *,
        asset_class: str | None = None,
        asset_id: int | None = None,
        **filters: Any,
    ) -> pd.DataFrame:
        """Extra filters core accepts: types, since, until."""
        return self._call(
            read_api.transactions,
            asset_class=_klass(asset_class),
            asset_id=asset_id,
            **filters,
        )

    def assets(self, *, asset_class: str | None = None) -> pd.DataFrame:
        return self._call(read_api.assets, asset_class=_klass(asset_class))

    def last_sync(self) -> pd.DataFrame:
        return self._call(read_api.last_sync)

    def sync_version(self) -> str:
        return self._call(read_api.sync_version)

    def newest_close(self) -> date | None:
        """Return the newest day prices holds a close for, or None."""
        result = self._call(read_api.newest_close)
        if result is None:
            return None
        return date.fromisoformat(result)

    def outdated_values(
        self, *, as_of: date, asset_class: str | None = None
    ) -> list[int]:
        return self._call(
            read_api.outdated_values,
            as_of=as_of.isoformat(),
            asset_class=_klass(asset_class),
        )

    def staleness(self, today: date) -> Any:
        """Return why the prices are stale, or None when they are fresh."""
        result = self._call(read_api.staleness, today)
        if result is None:
            return None
        # Convert the string fields to dates
        return _Staleness(
            reason=result.reason,
            newest_close=(
                date.fromisoformat(result.newest_close) if result.newest_close else None
            ),
            expected=date.fromisoformat(result.expected),
        )

    def is_stale(self, today: date) -> bool:
        return self._call(read_api.is_stale, today)

    def preview_import(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> Any:
        return self._call(
            read_api.preview_import,
            data,
            filename,
            platform_hint,
        )

    def download_status(self, source: str) -> dict[str, Any]:
        return self._call(read_api.download_status, source)

    # --------------------------------------------------------------- writes

    def import_file(
        self, data: bytes, filename: str, platform_hint: str | None = None
    ) -> Any:
        return self._call(
            read_api.import_file,
            data,
            filename,
            platform_hint,
        )

    def confirm_download(self, run_id: int) -> Any:
        return self._call(read_api.confirm_download, run_id)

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
        """core.read_api.add_asset takes a NewAsset positionally, not kwargs."""
        return self._call(
            read_api.add_asset,
            NewAsset(
                asset_class=AssetClass(asset_class),
                identifier=identifier,
                currency=currency,
                isin=isin,
                name=name,
                price_source=PriceSource(price_source),
                source_ref=source_ref,
                extra=extra,
            ),
        )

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
        return self._call(
            read_api.add_trade,
            asset_class=AssetClass(asset_class),
            identifier=identifier,
            date=date.isoformat(),
            tx_type=TxType(tx_type),
            amount=amount,
            currency=currency,
            quantity=quantity,
            price=price,
            name=name,
            isin=isin,
            price_source=PriceSource(price_source),
            source_ref=source_ref,
            extra=extra,
            asset_extra=asset_extra,
        ).inserted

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
    ) -> int:
        return self._call(
            read_api.add_income,
            asset_class=AssetClass(asset_class),
            identifier=identifier,
            date=date.isoformat(),
            tx_type=TxType(tx_type),
            amount=amount,
            currency=currency,
            name=name,
            isin=isin,
            price_source=PriceSource(price_source),
            source_ref=source_ref,
            extra=extra,
            asset_extra=asset_extra,
        ).inserted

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
        return self._call(
            read_api.add_value_snapshot,
            asset_class=AssetClass(asset_class),
            identifier=identifier,
            date=date.isoformat(),
            value=value,
            currency=currency,
            name=name,
            source_ref=source_ref,
            extra=extra,
        )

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
        return self._call(
            read_api.add_p2p_transaction,
            platform=platform,
            date=date.isoformat(),
            raw_type=raw_type,
            amount=amount,
            currency=currency,
            loan_id=loan_id,
            country=country,
            loan_status=loan_status,
        ).inserted


# Mypy conformance check: CoreApi must satisfy the ReadApi protocol
api: ui_api.ReadApi = CoreApi()
