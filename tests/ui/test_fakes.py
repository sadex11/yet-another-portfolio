from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from yap.ui.api import ReadApi
from tests.ui.fakes import AS_OF, FakeReadApi


def test_fake_satisfies_the_protocol(fake_api: FakeReadApi) -> None:
    assert isinstance(fake_api, ReadApi)


def test_positions_cover_every_class(fake_api: FakeReadApi) -> None:
    positions = fake_api.positions(as_of=AS_OF, display_ccy="CZK")
    assert list(positions.columns) == [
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
    assert set(positions["asset_class"]) == {
        "etf",
        "stock",
        "crypto",
        "bond",
        "fund",
        "p2p",
    }
    assert positions["weight"].sum() == pytest.approx(1.0)
    assert positions["price_date"].iloc[0] == "2026-09-10"


def test_weight_is_normalised_over_the_rows_returned(fake_api: FakeReadApi) -> None:
    etfs = fake_api.positions(as_of=AS_OF, display_ccy="CZK", asset_class="etf")
    assert etfs["weight"].sum() == pytest.approx(1.0)


def test_pnl_follows_the_sign_convention(fake_api: FakeReadApi) -> None:
    positions = fake_api.positions(as_of=AS_OF, display_ccy="CZK")
    expected = positions["value"] - positions["net_invested"] + positions["income"]
    pd.testing.assert_series_equal(positions["pnl"], expected, check_names=False)


def test_pnl_pct_is_a_fraction(fake_api: FakeReadApi) -> None:
    positions = fake_api.positions(as_of=AS_OF, display_ccy="CZK").set_index(
        "identifier"
    )
    row = positions.loc["VWCE"]
    assert row["pnl_pct"] == pytest.approx(row["pnl"] / row["net_invested"])
    assert abs(row["pnl_pct"]) < 1.0


def test_delta_pct_is_a_fraction(fake_api: FakeReadApi) -> None:
    from yap.ui.intervals import Interval

    series = fake_api.value_series(display_ccy="CZK", to=AS_OF)
    delta = fake_api.interval_delta(series, interval=Interval.ALL, as_of=AS_OF)
    assert delta.pct == pytest.approx(delta.value_change / abs(delta.start))


def test_display_currency_scales_values(fake_api: FakeReadApi) -> None:
    czk = fake_api.positions(as_of=AS_OF, display_ccy="CZK")["value"].sum()
    eur = fake_api.positions(as_of=AS_OF, display_ccy="EUR")["value"].sum()
    assert eur == pytest.approx(czk / 25.0)


def test_value_series_ends_on_as_of(fake_api: FakeReadApi) -> None:
    series = fake_api.value_series(display_ccy="CZK", to=AS_OF)
    assert series["date"].iloc[-1] == pd.Timestamp(AS_OF)
    assert set(series.columns) == {
        "date",
        "key",
        "value",
        "net_invested",
        "income_cum",
        "pnl",
        "is_snapshot",
    }


def test_p2p_transactions_expose_loan_columns(fake_api: FakeReadApi) -> None:
    tx = fake_api.transactions(asset_class="p2p")
    assert len(tx) == 20
    assert {"raw_type", "loan_id", "country", "loan_status"} <= set(tx.columns)
    assert "tx_type" not in tx.columns


def test_p2p_transactions_keep_the_raw_extra_json(fake_api: FakeReadApi) -> None:
    """core.metrics.p2p.normalize re-parses `extra`; without it the loan fields vanish."""
    tx = fake_api.transactions(asset_class="p2p")
    parsed = json.loads(str(tx.loc[0, "extra"]))
    assert parsed["raw_type"] == tx.loc[0, "raw_type"]
    assert parsed["loan_id"] == tx.loc[0, "loan_id"]


def test_transaction_columns_match_the_core_fetch_frame(fake_api: FakeReadApi) -> None:
    tx = fake_api.transactions(asset_class="etf")
    assert list(tx.columns) == [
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


def test_price_series_columns_match_core(fake_api: FakeReadApi) -> None:
    frame = fake_api.price_series(asset_id=1, display_ccy="CZK", to=AS_OF)
    assert list(frame.columns) == [
        "date",
        "price",
        "buy_quantity",
        "buy_price",
        "sell_quantity",
        "sell_price",
    ]
    assert frame["buy_quantity"].notna().sum() == 1
    assert frame["sell_quantity"].notna().sum() == 1


def test_income_series_columns_match_core(fake_api: FakeReadApi) -> None:
    frame = fake_api.income_series(display_ccy="CZK")
    assert list(frame.columns) == ["date", "key", "income"]
    assert set(frame["key"]) == {"total"}


def test_last_sync_columns_match_core(fake_api: FakeReadApi) -> None:
    assert list(fake_api.last_sync().columns) == [
        "job",
        "status",
        "started_at",
        "finished_at",
        "rows_written",
        "last_success_at",
        "last_error",
    ]


def test_assets_columns_match_core(fake_api: FakeReadApi) -> None:
    frame = fake_api.assets(asset_class="bond")
    assert list(frame.columns) == [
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
    attrs = frame.loc[0, "attrs"]
    assert isinstance(attrs, dict) and attrs["due_date"] == "2029-03-31"


def test_ref_date_matches_core_interval_semantics() -> None:
    from tests.ui.fakes import _ref_date

    assert _ref_date(date(2026, 9, 10), "1M") == date(2026, 8, 10)
    assert _ref_date(date(2026, 3, 31), "1M") == date(2026, 2, 28)
    assert _ref_date(date(2026, 9, 10), "1Y") == date(2025, 9, 10)
    assert _ref_date(date(2026, 9, 10), "YTD") == date(2025, 12, 31)
    assert _ref_date(date(2026, 9, 10), "ALL") is None


def test_empty_api_returns_empty_but_typed_frames(empty_api: FakeReadApi) -> None:
    positions = empty_api.positions(as_of=AS_OF, display_ccy="CZK")
    assert positions.empty
    assert "pnl_pct" in positions.columns
    assert empty_api.value_series(display_ccy="CZK", to=AS_OF).empty


def test_writes_are_recorded_and_bump_the_version(fake_api: FakeReadApi) -> None:
    before = fake_api.sync_version()
    fake_api.add_income(
        asset_class="stock",
        identifier="MSFT",
        date=date(2026, 9, 1),
        tx_type="DIVIDEND",
        amount=12.5,
        currency="USD",
    )
    assert fake_api.calls[-1][0] == "add_income"
    assert fake_api.sync_version() != before
