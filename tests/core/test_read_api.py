"""The facade the UI talks to."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from yap.core import read_api
from yap.core.metrics.fx_matrix import (
    convert_at_date,
    daily_grid,
    to_display_matrix,
)
from yap.core.metrics.intervals import Interval
from yap.core.metrics.returns import MIN_HISTORY_DAYS, total_value, xirr
from yap.core.models import INVESTED_TYPES, AssetClass, PriceSource, TxType
from yap.core.repositories import sync_runs

from tests.core.conftest import Seeder


def finished_run(
    conn: sqlite3.Connection,
    job: str,
    *,
    status: str = "success",
    finished_at: str,
) -> None:
    """Insert one closed sync run with an exact ``finished_at``.

    ``sync_runs.finish`` stamps ``datetime('now')``, which no date assertion can
    pin down, so the staleness tests write the journal row themselves.
    """
    conn.execute(
        "INSERT INTO sync_runs (job, started_at, finished_at, status) "
        "VALUES (?, ?, ?, ?)",
        (job, finished_at, finished_at, status),
    )


@pytest.fixture
def portfolio(conn: sqlite3.Connection, seed: Seeder) -> dict[str, int]:
    """Two priced assets in different currencies, a bond and a snapshot fund."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        currency="EUR",
        name="iShares Core S&P 500",
        price_source=PriceSource.YFINANCE,
    )
    stock = seed.asset(
        asset_class=AssetClass.STOCK,
        identifier="KOMB.PR",
        currency="CZK",
        name="Komerční banka",
        price_source=PriceSource.YFINANCE,
    )
    bond = seed.asset(
        asset_class=AssetClass.BOND,
        identifier="S-24 02",
        currency="CZK",
        price_source=PriceSource.NONE,
    )
    fund = seed.asset(
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        currency="CZK",
        price_source=PriceSource.SNAPSHOT,
    )

    seed.tx(
        asset_id=etf,
        date="2026-09-07",
        type=TxType.BUY,
        amount=1000.0,
        quantity=2.0,
        price=500.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=etf,
        date="2026-09-10",
        type=TxType.SELL,
        amount=530.0,
        quantity=1.0,
        price=530.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=stock,
        date="2026-09-07",
        type=TxType.BUY,
        amount=20000.0,
        quantity=20.0,
        price=1000.0,
        currency="CZK",
    )
    seed.tx(
        asset_id=stock,
        date="2026-09-09",
        type=TxType.DIVIDEND,
        amount=500.0,
        currency="CZK",
    )
    seed.tx(
        asset_id=bond,
        date="2026-09-07",
        type=TxType.BUY,
        amount=25000.0,
        quantity=1.0,
        currency="CZK",
    )
    seed.tx(
        asset_id=fund,
        date="2026-09-07",
        type=TxType.BUY,
        amount=50000.0,
        currency="CZK",
    )

    for day, close in (("2026-09-07", 500.0), ("2026-09-10", 520.0)):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    for day, close in (("2026-09-07", 1000.0), ("2026-09-10", 1050.0)):
        seed.price(asset_id=stock, date=day, close=close, currency="CZK")
    seed.price(asset_id=fund, date="2026-09-10", close=51000.0, currency="CZK")

    for day in ("2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10"):
        seed.fx(day, "CZK", 25.0)
        seed.fx(day, "USD", 1.1)

    return {"etf": etf, "stock": stock, "bond": bond, "fund": fund}


@pytest.fixture
def snapshot_portfolio(conn: sqlite3.Connection, seed: Seeder) -> dict[str, int]:
    """One DPS-style snapshot fund with a contribution between two snapshots.

    Mirrors the shape of the ``xfail`` test in ``tests/core/test_returns.py``
    (a snapshot on day 0, a contribution on a day with no snapshot, then a
    later snapshot showing a small real gain), but seeded as a real
    asset/transactions so ``read_api.returns()``/``growth_series()`` can be
    exercised end to end.
    """
    fund = seed.asset(
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        currency="CZK",
        price_source=PriceSource.SNAPSHOT,
    )
    seed.tx(
        asset_id=fund,
        date="2026-01-01",
        type=TxType.BUY,
        amount=1000.0,
        currency="CZK",
    )
    seed.price(asset_id=fund, date="2026-01-01", close=1000.0, currency="CZK")
    seed.tx(
        asset_id=fund,
        date="2026-01-16",
        type=TxType.BUY,
        amount=500.0,
        currency="CZK",
    )
    seed.price(asset_id=fund, date="2026-04-01", close=1550.0, currency="CZK")
    seed.fx("2026-01-01", "CZK", 25.0)
    return {"fund": fund}


@pytest.fixture
def mixed_priced_and_snapshot_total(
    conn: sqlite3.Connection, seed: Seeder
) -> dict[str, int]:
    """A priced ETF and a snapshot fund, both bought the SAME day.

    The realistic post-migration shape this task fixes: the whole portfolio
    (``by="total"``) always has at least one snapshot-priced holding
    alongside normally-priced ones, and I-2 says that must not blank
    TWR/drawdown for the whole scope -- only a wholly-snapshot scope should.
    Both assets start together so this fixture is deliberately the
    *non*-edge-case: the priced-only fallback's date range should exactly
    match the full scope's, with no leading NaN to align.
    """
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    fund = seed.asset(
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        currency="EUR",
        price_source=PriceSource.SNAPSHOT,
    )
    seed.tx(
        asset_id=etf,
        date="2026-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=fund,
        date="2026-01-01",
        type=TxType.BUY,
        amount=500.0,
        currency="EUR",
    )
    for day, close in (
        ("2026-01-01", 100.0),
        ("2026-04-01", 80.0),
        ("2026-09-10", 130.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    seed.price(asset_id=fund, date="2026-01-01", close=500.0, currency="EUR")
    seed.fx("2026-01-01", "CZK", 25.0)
    return {"etf": etf, "fund": fund}


@pytest.fixture
def priced_asset_bought_after_a_snapshot_asset(
    conn: sqlite3.Connection, seed: Seeder
) -> dict[str, int]:
    """The critical date-alignment edge case: a snapshot fund already exists
    when a priced ETF is bought three months later, both folded into the same
    whole-portfolio ("total") scope.

    ``value_series()``'s day grid always starts at the *scope*'s earliest
    transaction (the fund's, 2026-01-01) -- so the priced-only fallback must
    start its own curve at the ETF's own inception (2026-04-01) instead, and
    a caller aligning it back onto the full grid must see NaN for every day
    before that, never a fabricated value and never a crash from the two
    frames having different lengths.
    """
    fund = seed.asset(
        asset_class=AssetClass.FUND,
        identifier="Pension Fund",
        currency="EUR",
        price_source=PriceSource.SNAPSHOT,
    )
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=fund,
        date="2026-01-01",
        type=TxType.BUY,
        amount=500.0,
        currency="EUR",
    )
    seed.price(asset_id=fund, date="2026-01-01", close=500.0, currency="EUR")
    seed.tx(
        asset_id=etf,
        date="2026-04-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (
        ("2026-04-01", 100.0),
        ("2026-06-01", 80.0),
        ("2026-09-10", 130.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    seed.fx("2026-01-01", "CZK", 25.0)
    return {"fund": fund, "etf": etf}


def test_load_ledger_returns_the_four_frames(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    loaded = read_api.load_ledger(conn)

    assert len(loaded.assets) == 4
    assert len(loaded.transactions) == 6
    assert len(loaded.prices) == 5
    assert not loaded.fx.empty


def test_load_ledger_filters_by_class(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    loaded = read_api.load_ledger(conn, AssetClass.ETF)

    assert list(loaded.assets["identifier"]) == ["WRLD.DE"]
    assert set(loaded.transactions["asset_id"]) == {portfolio["etf"]}
    assert set(loaded.prices["asset_id"]) == {portfolio["etf"]}


def test_positions_value_the_portfolio_in_the_display_currency(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    frame = read_api.positions(conn, as_of="2026-09-10", display_ccy="CZK").set_index(
        "identifier"
    )

    assert frame.loc["WRLD.DE", "value"] == pytest.approx(1 * 520.0 * 25.0)
    assert frame.loc["KOMB.PR", "value"] == pytest.approx(20 * 1050.0)
    assert frame.loc["S-24 02", "value"] == pytest.approx(25000.0)
    assert frame.loc["Pension Fund", "value"] == pytest.approx(51000.0)
    assert frame["weight"].sum() == pytest.approx(1.0)


def test_positions_can_be_filtered_by_class(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    frame = read_api.positions(
        conn, as_of="2026-09-10", display_ccy="CZK", asset_class=AssetClass.BOND
    )

    assert list(frame["identifier"]) == ["S-24 02"]
    # ``weight`` is renormalised over the rows returned, not over the portfolio.
    assert frame["weight"].sum() == pytest.approx(1.0)


def test_value_series_is_daily_and_satisfies_the_pl_identity(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    series = read_api.value_series(conn, display_ccy="CZK", to="2026-09-10")

    assert list(series.columns) == [
        "date",
        "key",
        "value",
        "net_invested",
        "income_cum",
        "pnl",
        "is_snapshot",
    ]
    assert len(series) == 4
    assert (
        series["pnl"]
        - (series["value"] - series["net_invested"] + series["income_cum"])
    ).abs().max() == pytest.approx(0.0)


def test_value_series_can_split_by_class_or_asset(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    by_class = read_api.value_series(
        conn, display_ccy="CZK", to="2026-09-10", by="asset_class"
    )
    by_asset = read_api.value_series(
        conn, display_ccy="CZK", to="2026-09-10", by="asset"
    )

    assert set(by_class["key"]) == {"etf", "stock", "bond", "fund"}
    # Assets are keyed by id, which is what the UI already has in hand.
    assert set(by_asset["key"]) == set(portfolio.values())


def test_value_series_flags_is_snapshot_per_key(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    series = read_api.value_series(
        conn, display_ccy="CZK", to="2026-09-10", by="asset_class"
    )

    fund_rows = series[series["key"] == "fund"]
    assert bool(fund_rows["is_snapshot"].all())
    other_rows = series[series["key"] != "fund"]
    assert not bool(other_rows["is_snapshot"].any())


def test_value_series_honours_from_and_asset_filters(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    series = read_api.value_series(
        conn,
        display_ccy="CZK",
        asset_id=portfolio["etf"],
        from_="2026-09-09",
        to="2026-09-10",
    )

    assert list(series["date"].dt.strftime("%Y-%m-%d")) == ["2026-09-09", "2026-09-10"]
    # The 2026-09-07 purchase is still in the cost basis on the 9th.
    assert series["net_invested"].iloc[0] == pytest.approx(1000.0 * 25.0)


def test_value_series_can_be_filtered_by_class(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    series = read_api.value_series(
        conn, display_ccy="CZK", asset_class=AssetClass.BOND, to="2026-09-10"
    )

    assert series["value"].iloc[-1] == pytest.approx(25000.0)


def test_an_unknown_by_value_is_rejected(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    with pytest.raises(ValueError, match="sector"):
        read_api.value_series(conn, display_ccy="CZK", to="2026-09-10", by="sector")


def test_a_price_for_an_unheld_asset_cannot_break_the_series(
    conn: sqlite3.Connection, seed: Seeder, portfolio: dict[str, int]
) -> None:
    """A stale close in an unknown currency is not a holding, so it is ignored."""
    orphan = seed.asset(
        asset_class=AssetClass.STOCK,
        identifier="ORPH.L",
        currency="GBP",
        price_source=PriceSource.YFINANCE,
    )
    seed.price(asset_id=orphan, date="2026-09-10", close=42.0, currency="GBP")

    series = read_api.value_series(conn, display_ccy="CZK", to="2026-09-10")

    assert len(series) == 4


def test_a_missing_rate_reaches_the_caller(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    with pytest.raises(read_api.MissingFx):
        read_api.value_series(conn, display_ccy="GBP", to="2026-09-10")


def test_interval_delta_is_re_exported_and_works_on_a_value_series(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    series = read_api.value_series(conn, display_ccy="CZK", to="2026-09-10")

    delta = read_api.interval_delta(
        series, interval=read_api.Interval.D1, as_of=date(2026, 9, 10)
    )

    assert delta.value_change == pytest.approx(
        series["value"].iloc[-1] - series["value"].iloc[-2]
    )


def test_income_series_is_in_the_display_currency(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    frame = read_api.income_series(conn, display_ccy="CZK", freq="M")

    assert list(frame.columns) == ["date", "key", "income"]
    assert frame["income"].sum() == pytest.approx(500.0)
    assert read_api.income_series(conn, display_ccy="EUR", freq="M")[
        "income"
    ].sum() == pytest.approx(20.0)


def test_income_series_ignores_a_trade_in_a_currency_with_no_rate(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A BUY the FX table cannot convert must not take the income chart down."""
    rateless = seed.asset(
        asset_class=AssetClass.STOCK, identifier="RATELESS", currency="GBP"
    )
    seed.tx(
        asset_id=rateless,
        date="2026-09-08",
        type=TxType.BUY,
        amount=100.0,
        quantity=1.0,
        currency="GBP",
    )
    payer = seed.asset(asset_class=AssetClass.BOND, identifier="S-24 02")
    seed.tx(
        asset_id=payer,
        date="2026-09-09",
        type=TxType.INTEREST,
        amount=7.0,
        currency="EUR",
    )

    frame = read_api.income_series(conn, display_ccy="EUR", freq="M")

    assert frame["income"].sum() == pytest.approx(7.0)
    with pytest.raises(read_api.MissingFx):
        read_api.value_series(conn, display_ccy="EUR", to="2026-09-10")


def test_income_series_can_be_filtered_by_class(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    assert read_api.income_series(
        conn, display_ccy="CZK", asset_class=AssetClass.BOND
    ).empty


def test_price_series_carries_trade_markers(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    frame = read_api.price_series(
        conn,
        asset_id=portfolio["etf"],
        display_ccy="CZK",
        from_="2026-09-07",
        to="2026-09-10",
    )

    assert list(frame.columns) == [
        "date",
        "price",
        "buy_quantity",
        "buy_price",
        "sell_quantity",
        "sell_price",
    ]
    assert frame["price"].iloc[0] == pytest.approx(500.0 * 25.0)
    assert frame["buy_quantity"].iloc[0] == pytest.approx(2.0)
    assert frame["buy_price"].iloc[0] == pytest.approx(500.0)
    assert frame["sell_quantity"].iloc[-1] == pytest.approx(-1.0)
    assert pd.isna(frame["buy_quantity"].iloc[-1])


def test_price_series_of_an_asset_without_prices_is_all_nan(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    frame = read_api.price_series(
        conn,
        asset_id=portfolio["bond"],
        display_ccy="CZK",
        from_="2026-09-07",
        to="2026-09-10",
    )

    assert len(frame) == 4
    assert frame["price"].isna().all()
    assert frame["buy_quantity"].iloc[0] == pytest.approx(1.0)


def test_transactions_expose_the_p2p_extras(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    p2p = seed.asset(asset_class=AssetClass.P2P, identifier="Lender A", currency="EUR")
    seed.tx(
        asset_id=p2p,
        date="2026-09-10",
        type=TxType.BUY,
        amount=22.0,
        extra={
            "raw_type": "INVESTMENT",
            "loan_id": "5001",
            "country": "Lithuania",
            "loan_status": "CURRENT",
        },
    )

    frame = read_api.transactions(conn, asset_class=AssetClass.P2P)

    assert frame.loc[0, "loan_id"] == "5001"
    assert frame.loc[0, "raw_type"] == "INVESTMENT"
    assert frame.loc[0, "country"] == "Lithuania"
    assert frame.loc[0, "loan_status"] == "CURRENT"
    # The raw JSON stays, so a caller can read a field nobody unpacked.
    assert "extra" in frame.columns


def test_transactions_pass_filters_through(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    assert len(read_api.transactions(conn, asset_id=portfolio["etf"])) == 2
    assert len(read_api.transactions(conn, types=[TxType.DIVIDEND])) == 1
    assert len(read_api.transactions(conn, since="2026-09-09")) == 2
    assert len(read_api.transactions(conn, until="2026-09-07")) == 4


def test_assets_expose_extra_as_a_dict_column(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.asset(
        asset_class=AssetClass.BOND,
        identifier="S-24 02",
        currency="CZK",
        extra={"interest_rate": 8.5, "due_date": "2029-05-01"},
    )

    frame = read_api.assets(conn, AssetClass.BOND)

    assert frame.loc[0, "attrs"] == {"interest_rate": 8.5, "due_date": "2029-05-01"}
    assert frame.loc[0, "identifier"] == "S-24 02"


def test_sync_version_changes_when_anything_changes(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    before = read_api.sync_version(conn)

    asset_id = seed.asset()
    after_asset = read_api.sync_version(conn)
    seed.tx(asset_id=asset_id, date="2026-09-10", type=TxType.BUY, amount=1.0)
    after_tx = read_api.sync_version(conn)
    seed.price(asset_id=asset_id, date="2026-09-10", close=1.0)
    after_price = read_api.sync_version(conn)
    run = sync_runs.start(conn, "fx")
    sync_runs.finish(conn, run, "success")
    after_sync = read_api.sync_version(conn)

    assert before == after_asset  # assets alone are not part of the key
    assert len({after_tx, after_price, after_sync}) == 3
    assert after_tx != before


def test_sync_version_of_an_empty_database_is_all_zeros(
    conn: sqlite3.Connection,
) -> None:
    assert read_api.sync_version(conn) == "0:0:0:0:0"


def test_last_sync_summarises_the_journal(conn: sqlite3.Connection) -> None:
    run = sync_runs.start(conn, "prices")
    sync_runs.finish(conn, run, "success", rows_written=10)

    frame = read_api.last_sync(conn)

    assert list(frame["job"]) == ["prices"]
    assert frame.loc[0, "status"] == "success"
    assert list(frame.columns) == list(sync_runs.LAST_RUN_COLUMNS)


def test_the_trading_calendar_is_re_exported() -> None:
    assert read_api.last_business_day(date(2026, 9, 14)) == date(2026, 9, 14)
    assert read_api.previous_business_day(date(2026, 9, 14)) == date(2026, 9, 11)


def test_no_prices_at_all_is_stale(conn: sqlite3.Connection) -> None:
    assert read_api.is_stale(conn, date(2026, 9, 10)) is True


def test_fresh_prices_and_a_finished_price_sync_are_not_stale(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)
    finished_run(conn, "prices", finished_at="2026-09-11 18:05:00")

    # Friday's close covers Saturday, Sunday and Monday morning.
    assert read_api.is_stale(conn, date(2026, 9, 12)) is False
    assert read_api.is_stale(conn, date(2026, 9, 14)) is False


def test_prices_older_than_the_last_business_day_are_stale(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)
    finished_run(conn, "prices", finished_at="2026-09-11 18:05:00")

    # Tuesday wants Monday's close, and there is none.
    assert read_api.is_stale(conn, date(2026, 9, 15)) is True


def test_a_price_sync_that_has_not_run_is_stale(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A close can sit in the table while the job that refreshes it is dead."""
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)

    assert read_api.is_stale(conn, date(2026, 9, 14)) is True

    finished_run(conn, "prices", status="failed", finished_at="2026-09-14 09:00:00")
    assert read_api.is_stale(conn, date(2026, 9, 14)) is True

    finished_run(conn, "fx", finished_at="2026-09-14 09:00:00")
    assert read_api.is_stale(conn, date(2026, 9, 14)) is True

    finished_run(conn, "prices", finished_at="2026-09-14 09:05:00")
    assert read_api.is_stale(conn, date(2026, 9, 14)) is False


def test_newest_close_is_the_last_day_prices_holds(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    assert read_api.newest_close(conn) is None

    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-11", close=2.0)

    assert read_api.newest_close(conn) == "2026-09-11"


def test_anchoring_on_the_newest_close_measures_the_last_real_move(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    """The grid is dense, so a Saturday ``as_of`` would compare a fill to itself."""
    anchor = read_api.newest_close(conn)
    assert anchor == "2026-09-10"

    series = read_api.value_series(conn, display_ccy="CZK", to="2026-09-12")
    flat = read_api.interval_delta(
        series, interval=read_api.Interval.D1, as_of=date(2026, 9, 12)
    )
    anchored = read_api.interval_delta(
        series, interval=read_api.Interval.D1, as_of=anchor
    )

    assert flat.value_change == pytest.approx(0.0)
    assert anchored.value_change != pytest.approx(0.0)


def test_staleness_names_an_empty_price_table(conn: sqlite3.Connection) -> None:
    stale = read_api.staleness(conn, date(2026, 9, 14))

    assert stale is not None
    assert stale.reason == "no_prices"
    assert stale.newest_close is None
    assert stale.expected == "2026-09-11"


def test_staleness_names_prices_that_are_behind(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)
    finished_run(conn, "prices", finished_at="2026-09-11 18:05:00")

    stale = read_api.staleness(conn, date(2026, 9, 15))

    assert stale is not None
    assert stale.reason == "behind"
    assert (stale.newest_close, stale.expected) == ("2026-09-11", "2026-09-14")


def test_staleness_names_a_price_job_that_has_not_succeeded(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Current closes with a dead job: the reason the row counts cannot show."""
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)

    stale = read_api.staleness(conn, date(2026, 9, 14))

    assert stale is not None
    assert stale.reason == "no_successful_run"
    assert (stale.newest_close, stale.expected) == ("2026-09-11", "2026-09-11")


def test_staleness_is_none_when_the_data_is_fresh(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)
    finished_run(conn, "prices", finished_at="2026-09-11 18:05:00")

    assert read_api.staleness(conn, date(2026, 9, 14)) is None


@pytest.mark.parametrize(
    "today", [date(2026, 9, 12), date(2026, 9, 14), date(2026, 9, 15)]
)
def test_is_stale_never_disagrees_with_staleness(
    conn: sqlite3.Connection, seed: Seeder, today: date
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-11", close=1.0)
    finished_run(conn, "prices", finished_at="2026-09-11 18:05:00")

    assert read_api.is_stale(conn, today) is (
        read_api.staleness(conn, today) is not None
    )


def test_every_read_survives_an_empty_database(conn: sqlite3.Connection) -> None:
    assert read_api.positions(conn, as_of="2026-09-10", display_ccy="CZK").empty
    assert read_api.value_series(conn, display_ccy="CZK", to="2026-09-10").empty
    assert list(
        read_api.value_series(conn, display_ccy="CZK", to="2026-09-10").columns
    ) == [
        "date",
        "key",
        "value",
        "net_invested",
        "income_cum",
        "pnl",
        "is_snapshot",
    ]
    assert read_api.income_series(conn, display_ccy="CZK").empty
    assert read_api.transactions(conn).empty
    assert read_api.assets(conn).empty
    assert read_api.last_sync(conn).empty
    assert read_api.sync_version(conn)
    assert read_api.load_ledger(conn).assets.empty
    assert read_api.DISPLAY_CURRENCIES == ("CZK", "EUR", "USD")


def test_the_facade_publishes_the_position_columns(
    conn: sqlite3.Connection, portfolio: dict[str, int]
) -> None:
    """A UI table names its columns from the facade, never from a metric."""
    assert "POSITION_COLUMNS" in read_api.__all__
    assert list(
        read_api.positions(conn, as_of="2026-09-10", display_ccy="CZK").columns
    ) == list(read_api.POSITION_COLUMNS)


def test_the_facade_holds_no_sql_of_its_own() -> None:
    """Every query lives in a repository; the facade only composes them."""
    source = Path(read_api.__file__).read_text(encoding="utf-8")

    assert "SELECT" not in source


def test_returns_dietz_includes_income(
    conn: sqlite3.Connection, seed: Seeder, portfolio: dict[str, int]
) -> None:
    """Dietz's start/end values must be ``total_value`` (``value + income_cum``).

    The ``portfolio`` fixture's total ``value_series`` in CZK is:

    ==========  ========  ============  ==========
    date        value     net_invested  income_cum
    ==========  ========  ============  ==========
    2026-09-07  120000.0  120000.0      0.0
    2026-09-08  120000.0  120000.0      0.0
    2026-09-09  120000.0  120000.0      500.0   (the stock's DIVIDEND)
    2026-09-10  110000.0  106750.0      500.0
    ==========  ========  ============  ==========

    Over the whole (``ALL``) window: ``net_flow = 106750 - 120000 = -13250``
    (all on the last day, so it carries zero Dietz weight); with
    ``total_value`` the start/end values are ``120000 + 0 = 120000`` and
    ``110000 + 500 = 110500``, giving
    ``gain = 110500 - 120000 - (-13250) = 3750`` and
    ``dietz_pct = 3750 / average_capital``, where ``average_capital`` is
    unaffected by income (it is built from ``net_invested`` flows only) and
    equals the unweighted ``start_value`` of ``120000`` here (the only flow
    lands on the final day with zero weight). So ``dietz_pct == 3750 /
    120000 == 0.03125`` -- higher than the pre-Task-1 value-only figure of
    ``3250 / 120000 == 0.027083...``, proving income is now included.
    """
    result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="CZK"
    )
    assert result.dietz_pct == pytest.approx(0.03125, rel=1e-9)


def test_returns_computes_dietz_over_the_interval(
    conn: sqlite3.Connection, seed: Seeder, portfolio: dict[str, int]
) -> None:
    result = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
    )
    assert result.dietz_pct is not None
    assert isinstance(result.dietz_pct, float)


def test_returns_withholds_annualized_figures_under_the_guard(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Minor-2 regression: this asset is priced (YFINANCE), not a snapshot
    fund, so `twr_annualized_pct is None` here is isolated to the
    history-length guard -- it cannot also be explained by the (unrelated)
    snapshot gate, unlike the previous version of this test which reused the
    `portfolio` fixture (a snapshot-tainted series)."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="SHORTHOLD",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2026-09-07",
        type=TxType.BUY,
        amount=1000.0,
        quantity=2.0,
        price=500.0,
        currency="EUR",
    )
    seed.price(asset_id=etf, date="2026-09-07", close=500.0, currency="EUR")
    seed.price(asset_id=etf, date="2026-09-10", close=520.0, currency="EUR")

    # History spans only 2026-09-07 to 2026-09-10 -- 3 days, far under
    # MIN_HISTORY_DAYS.
    result = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
    )
    assert result.days < MIN_HISTORY_DAYS
    assert result.xirr_annualized_pct is None
    assert result.twr_annualized_pct is None
    # Dietz for the interval is unaffected by the guard.
    assert result.dietz_pct is not None


def test_returns_gives_real_annualized_figures_once_past_the_guard(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="LONGHOLD",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (("2025-01-01", 100.0), ("2026-09-10", 130.0)):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    for day in ("2025-01-01", "2026-09-10"):
        seed.fx(day, "CZK", 25.0)
        seed.fx(day, "USD", 1.1)

    result = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
        asset_class=AssetClass.ETF,
    )
    assert result.days >= MIN_HISTORY_DAYS
    assert result.xirr_annualized_pct is not None
    assert result.twr_annualized_pct is not None
    assert result.max_drawdown_pct is not None


def test_returns_xirr_terminal_cashflow_includes_income_precise_value(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Minor-6: XIRR's terminal-cashflow substitution (``total_value()`` =
    ``value + income_cum``) previously had only a not-None, structural check.
    This asserts the actual annualized figure against an independently
    computed ``xirr()`` call over the same cashflow list, with >=90 days of
    history and a real dividend folded into the terminal value -- the DIVIDEND
    itself is income, not an INVESTED_TYPES flow, so the only interim
    cashflow is the BUY."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="INCOMEHOLD",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=etf,
        date="2025-06-01",
        type=TxType.DIVIDEND,
        amount=50.0,
        currency="EUR",
    )
    for day, close in (("2025-01-01", 100.0), ("2026-09-10", 130.0)):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    for day in ("2025-01-01", "2026-09-10"):
        seed.fx(day, "CZK", 25.0)
        seed.fx(day, "USD", 1.1)

    result = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
        asset_class=AssetClass.ETF,
    )
    assert result.days >= MIN_HISTORY_DAYS

    # value = 10 * 130 = 1300, income_cum = 50 -> total_value = 1350; the
    # only INVESTED_TYPES flow is the BUY (the DIVIDEND is income, not a
    # flow, so it never appears as an interim cashflow).
    expected = xirr(
        [
            (pd.Timestamp("2025-01-01"), -1000.0),
            (pd.Timestamp("2026-09-10"), 1350.0),
        ]
    )
    assert expected is not None
    assert result.xirr_annualized_pct == pytest.approx(expected)


def test_returns_propagates_a_missing_fx_rate(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="NORATE",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2026-09-07",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    seed.price(asset_id=etf, date="2026-09-07", close=100.0, currency="EUR")
    # No FX rows seeded at all -- EUR -> CZK has no rate anywhere.
    with pytest.raises(read_api.MissingFx):
        read_api.returns(
            conn, interval=Interval.ALL, as_of="2026-09-07", display_ccy="CZK"
        )


def test_returns_still_propagates_missing_fx_past_the_guard(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A genuine missing rate still raises once ``days >= MIN_HISTORY_DAYS``.

    ``invested_tx`` in the guarded branch is now trimmed to ``as_of`` the same
    way ``value_series``'s own ``tx`` is, and is always a subset of it (same
    cutoff, filtered further by type) -- so a currency truly missing a rate
    anywhere in that window is caught by ``value_series``'s own conversion
    before the guarded branch's ``convert_at_date`` call is ever reached.
    That is fine: the point of this test is that the fix for the
    future-dated-transaction false positive did not also swallow real
    ``MissingFx`` errors once history is long enough to reach the guard --
    not which of the two (equivalent) call sites happens to raise first.
    """
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="LONGNORATE",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (("2025-01-01", 100.0), ("2026-09-10", 130.0)):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    # No FX rows seeded at all -- EUR -> CZK has no rate anywhere, and the
    # history here spans well past MIN_HISTORY_DAYS.
    with pytest.raises(read_api.MissingFx):
        read_api.returns(
            conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="CZK"
        )


def test_returns_dietz_is_clipped_to_the_interval_window(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """``Interval.M1``'s Dietz reflects only the last month, not the full run.

    The portfolio is flat from 2026-08-10 (the ``M1`` reference day for
    ``as_of=2026-09-10``) through the end, apart from a known +5% move on the
    very last day. An unrelated +100% move on 2026-03-01 -- well before the
    ``M1`` window -- would dominate ``Interval.ALL``'s figure if ``returns()``
    were not actually clipping the frame to the interval's window.
    """
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="WINDOWED",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2026-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (
        ("2026-01-01", 100.0),
        ("2026-03-01", 200.0),
        ("2026-08-10", 200.0),
        ("2026-09-10", 210.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")

    all_result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )
    month_result = read_api.returns(
        conn, interval=Interval.M1, as_of="2026-09-10", display_ccy="EUR"
    )

    # ALL: (210 - 100) / 100. M1: (210 - 200) / 200, from the 2026-08-10 anchor.
    assert all_result.dietz_pct == pytest.approx(1.10, rel=1e-6)
    assert month_result.dietz_pct == pytest.approx(0.05, rel=1e-6)
    assert month_result.dietz_pct != pytest.approx(all_result.dietz_pct)


def test_returns_ignores_transactions_dated_after_as_of_in_the_guarded_branch(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """The guarded XIRR branch must trim ``invested_tx`` to ``as_of`` too.

    ``value_series`` (and therefore the ``dietz``/``twr`` side of ``returns``)
    only ever sees transactions up to ``as_of`` -- ``load_ledger`` fetches the
    whole ledger unfiltered, and it is ``value_series`` that trims to
    ``to=as_of``. The 90-day-guarded XIRR branch rebuilds ``invested_tx``
    from ``ledger.transactions`` too, and must apply the same ``as_of`` trim
    before converting it: a transaction dated *after* ``as_of`` is not part
    of the portfolio's history "as of" that date and must neither blow up the
    FX conversion (it can fall outside the value series' own date grid) nor
    change the resulting figures -- callers ask "what were my returns as of
    last month" all the time while newer rows already exist in the ledger.
    """
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="FUTURETX",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (("2025-01-01", 100.0), ("2026-09-10", 130.0)):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")

    # Baseline: figures as of 2026-09-10, before the future-dated row exists.
    baseline = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )

    # Dated after `as_of` below -- value_series() never sees it (it trims to
    # `to`), and the guarded branch's `invested_tx` must not see it either.
    seed.tx(
        asset_id=etf,
        date="2026-09-15",
        type=TxType.BUY,
        amount=100.0,
        quantity=1.0,
        price=100.0,
        currency="EUR",
    )

    result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )

    assert result.xirr_annualized_pct is not None
    assert result.xirr_annualized_pct == pytest.approx(baseline.xirr_annualized_pct)
    assert result.twr_annualized_pct == pytest.approx(baseline.twr_annualized_pct)
    assert result.dietz_pct == pytest.approx(baseline.dietz_pct)


def test_growth_series_starts_at_one_hundred_per_key(
    conn: sqlite3.Connection, seed: Seeder, portfolio: dict[str, int]
) -> None:
    result = read_api.growth_series(
        conn, display_ccy="EUR", to="2026-09-10", by="asset_class"
    )
    assert not result.empty
    # The "fund" key is snapshot-tainted (the `portfolio` fixture's Fund Shop
    # DPS asset), so its index is all-NaN rather than anchored at 100.
    non_snapshot = result[result["key"] != "fund"]
    first_per_key = non_snapshot.sort_values("date").groupby("key").first()
    for value in first_per_key["index"]:
        assert value == pytest.approx(100.0)

    fund_rows = result[result["key"] == "fund"]
    assert not fund_rows.empty
    assert bool(fund_rows["index"].isna().all())


def test_returns_gates_twr_and_drawdown_for_a_snapshot_tainted_series(
    conn: sqlite3.Connection, snapshot_portfolio: dict[str, int]
) -> None:
    result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-04-15", display_ccy="CZK"
    )
    assert result.days >= MIN_HISTORY_DAYS
    assert result.max_drawdown_pct is None
    assert result.twr_annualized_pct is None
    assert result.dietz_pct is not None
    assert result.xirr_annualized_pct is not None


def test_growth_series_emits_nan_index_for_a_snapshot_tainted_key(
    conn: sqlite3.Connection, snapshot_portfolio: dict[str, int]
) -> None:
    series = read_api.growth_series(
        conn, display_ccy="CZK", to="2026-04-15", by="asset_class"
    )
    fund_rows = series[series["key"] == "fund"]
    assert not fund_rows.empty
    assert bool(fund_rows["index"].isna().all())


def test_returns_falls_back_to_priced_only_when_scope_has_some_priced_assets(
    conn: sqlite3.Connection, mixed_priced_and_snapshot_total: dict[str, int]
) -> None:
    """I-2 fix: a scope with SOME priced assets alongside a snapshot one must
    not blank TWR/drawdown for the whole scope -- only a wholly-snapshot
    scope does that (``test_returns_gates_twr_and_drawdown_for_a_snapshot_
    tainted_series`` above). Whole-portfolio ("total") figures must equal the
    ETF-only figures, since the ETF is the only priced asset in scope and
    both assets started the same day (no date-alignment gap here)."""
    whole = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )
    etf_only = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
        asset_class=AssetClass.ETF,
    )
    assert whole.days >= MIN_HISTORY_DAYS
    assert whole.max_drawdown_pct is not None
    assert whole.max_drawdown_pct == pytest.approx(etf_only.max_drawdown_pct)
    assert whole.twr_annualized_pct is not None
    assert whole.twr_annualized_pct == pytest.approx(etf_only.twr_annualized_pct)
    # Dietz/XIRR are computed off the combined series and untouched by this.
    assert whole.dietz_pct is not None
    assert whole.xirr_annualized_pct is not None


def test_growth_series_falls_back_to_priced_only_index_for_a_partly_snapshot_key(
    conn: sqlite3.Connection, mixed_priced_and_snapshot_total: dict[str, int]
) -> None:
    result = read_api.growth_series(
        conn, display_ccy="EUR", to="2026-09-10", by="total"
    )
    total_rows = result[result["key"] == "total"].sort_values("date")
    assert not total_rows.empty
    assert bool(total_rows["index"].notna().all())

    etf_only = read_api.growth_series(
        conn,
        display_ccy="EUR",
        to="2026-09-10",
        asset_class=AssetClass.ETF,
        by="total",
    )
    pd.testing.assert_series_equal(
        total_rows["index"].reset_index(drop=True),
        etf_only.sort_values("date")["index"].reset_index(drop=True),
        check_names=False,
    )


def test_drawdown_series_falls_back_to_priced_only_curve_for_a_partly_snapshot_key(
    conn: sqlite3.Connection, mixed_priced_and_snapshot_total: dict[str, int]
) -> None:
    result = read_api.drawdown_series(
        conn, display_ccy="EUR", to="2026-09-10", by="total"
    )
    total_rows = result[result["key"] == "total"]
    assert bool(total_rows["drawdown_pct"].notna().all())
    # The ETF dips from 100 to 80 then recovers to 130 -- a real, non-zero
    # trough, not the trivially-true "no NaN survived .dropna()" shape.
    assert float(total_rows["drawdown_pct"].min()) < 0.0


def test_returns_none_only_when_nothing_priced_exists_at_all(
    conn: sqlite3.Connection, snapshot_portfolio: dict[str, int]
) -> None:
    """Interface contract: ``max_drawdown_pct``/``twr_annualized_pct`` are
    ``None`` only when the priced-only fallback finds NOTHING priced in
    scope -- the ``snapshot_portfolio`` fixture holds a single, 100%-snapshot
    fund, so there is nothing to fall back to and the old gate's behaviour is
    preserved for this case."""
    result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-04-15", display_ccy="CZK"
    )
    assert result.days >= MIN_HISTORY_DAYS
    assert result.max_drawdown_pct is None
    assert result.twr_annualized_pct is None


def test_drawdown_series_is_nan_only_when_nothing_priced_exists_at_all(
    conn: sqlite3.Connection, snapshot_portfolio: dict[str, int]
) -> None:
    series = read_api.drawdown_series(
        conn, display_ccy="CZK", to="2026-04-15", by="asset_class"
    )
    fund_rows = series[series["key"] == "fund"]
    assert not fund_rows.empty
    assert bool(fund_rows["drawdown_pct"].isna().all())


def test_growth_series_aligns_a_later_starting_priced_asset_onto_the_full_grid(
    conn: sqlite3.Connection,
    priced_asset_bought_after_a_snapshot_asset: dict[str, int],
) -> None:
    """The critical date-alignment edge case (I-2/I-3 follow-up, item 5): the
    snapshot fund exists from 2026-01-01, the priced ETF only from
    2026-04-01 -- three months later, in the SAME "total" scope. The
    priced-only fallback must not fabricate a value for a day the ETF did not
    yet exist, and must not crash reindexing a shorter/later-starting series
    onto the full (fund-anchored) date grid."""
    result = read_api.growth_series(
        conn, display_ccy="EUR", to="2026-09-10", by="total"
    )
    total_rows = (
        result[result["key"] == "total"].sort_values("date").reset_index(drop=True)
    )
    assert not total_rows.empty
    # The full grid spans from the fund's own inception...
    assert total_rows["date"].iloc[0] == pd.Timestamp("2026-01-01")
    assert total_rows["date"].iloc[-1] == pd.Timestamp("2026-09-10")

    before_etf = total_rows[total_rows["date"] < pd.Timestamp("2026-04-01")]
    on_or_after_etf = total_rows[total_rows["date"] >= pd.Timestamp("2026-04-01")]
    assert not before_etf.empty
    assert not on_or_after_etf.empty
    # No fabricated value before the ETF existed...
    assert bool(before_etf["index"].isna().all())
    # ...but a real curve once it does, anchored at its own inception.
    assert bool(on_or_after_etf["index"].notna().all())
    assert on_or_after_etf["index"].iloc[0] == pytest.approx(100.0)

    # Matches the ETF's own standalone curve exactly from its own inception
    # onward -- proving the fallback is reindexed, not recomputed differently.
    etf_only = (
        read_api.growth_series(
            conn,
            display_ccy="EUR",
            to="2026-09-10",
            asset_class=AssetClass.ETF,
            by="total",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    pd.testing.assert_series_equal(
        on_or_after_etf["index"].reset_index(drop=True),
        etf_only["index"].reset_index(drop=True),
        check_names=False,
    )


def test_drawdown_series_aligns_a_later_starting_priced_asset_onto_the_full_grid(
    conn: sqlite3.Connection,
    priced_asset_bought_after_a_snapshot_asset: dict[str, int],
) -> None:
    """Mirrors the growth_series edge-case test above for drawdown_series."""
    result = read_api.drawdown_series(
        conn, display_ccy="EUR", to="2026-09-10", by="total"
    )
    total_rows = (
        result[result["key"] == "total"].sort_values("date").reset_index(drop=True)
    )
    before_etf = total_rows[total_rows["date"] < pd.Timestamp("2026-04-01")]
    on_or_after_etf = total_rows[total_rows["date"] >= pd.Timestamp("2026-04-01")]
    assert not before_etf.empty
    assert not on_or_after_etf.empty
    assert bool(before_etf["drawdown_pct"].isna().all())
    assert bool(on_or_after_etf["drawdown_pct"].notna().all())
    assert float(on_or_after_etf["drawdown_pct"].min()) < 0.0


def test_returns_annualizes_twr_over_the_priced_only_fallbacks_own_span(
    conn: sqlite3.Connection,
    priced_asset_bought_after_a_snapshot_asset: dict[str, int],
) -> None:
    """Regression: ``twr_annualized_pct`` must annualise over the
    priced-only fallback index's OWN span (the ETF's own 2026-04-01 to
    2026-09-10, ~162 days), not the whole (fund-anchored) scope's span from
    2026-01-01 (~252 days) -- using the wrong, wider denominator silently
    UNDERSTATES the annualised figure rather than raising or returning
    ``None``. Whole-scope and ETF-only figures must match exactly, since the
    ETF is the only priced asset in scope."""
    whole = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )
    etf_only = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
        asset_class=AssetClass.ETF,
    )
    assert whole.days >= MIN_HISTORY_DAYS  # the whole-scope gate still opens
    assert whole.twr_annualized_pct is not None
    assert whole.twr_annualized_pct == pytest.approx(etf_only.twr_annualized_pct)
    # The bug this guards against: annualising the *same* first/last index
    # values over the whole scope's wider (252-day) span instead of the
    # fallback's own (~162-day) span produces a materially different,
    # smaller number -- if this ever regresses, the assertion above would
    # start failing but wouldn't say why; assert the two are meaningfully
    # different (not just imprecise) to make an accidental "any float"
    # regression loud rather than a near-miss ``approx``.
    assert etf_only.twr_annualized_pct is not None
    whole_days = (pd.Timestamp("2026-09-10") - pd.Timestamp("2026-01-01")).days
    wrong_denominator_pct = (1.0 + etf_only.twr_annualized_pct) ** (
        (etf_only.days) / whole_days
    ) - 1.0
    assert whole.twr_annualized_pct != pytest.approx(wrong_denominator_pct, rel=1e-6)


def test_drawdown_series_shape_matches_growth_series_grouping(
    conn: sqlite3.Connection, seed: Seeder, portfolio: dict[str, int]
) -> None:
    for by in ("total", "asset_class", "asset"):
        dd = read_api.drawdown_series(conn, display_ccy="CZK", to="2026-09-10", by=by)
        growth = read_api.growth_series(conn, display_ccy="CZK", to="2026-09-10", by=by)
        assert set(dd["key"]) == set(growth["key"])


def test_drawdown_series_is_non_positive(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Minor-1 regression: the ``portfolio`` fixture's ``total`` key is
    snapshot-tainted (it holds a Pension Fund fund), so its drawdown is
    entirely NaN and ``.dropna() <= 0`` used to run over an empty set --
    trivially true regardless of whether drawdown is computed correctly.
    This asset is priced (YFINANCE, not SNAPSHOT) and dips and partially
    recovers, so the assertion below runs over real, non-NaN, non-positive
    (and genuinely negative at the trough) values."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="DIP",
        currency="CZK",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2026-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="CZK",
    )
    seed.price(asset_id=etf, date="2026-01-01", close=100.0, currency="CZK")
    seed.price(asset_id=etf, date="2026-01-10", close=80.0, currency="CZK")
    seed.price(asset_id=etf, date="2026-01-20", close=90.0, currency="CZK")
    seed.fx("2026-01-01", "CZK", 25.0)

    dd = read_api.drawdown_series(conn, display_ccy="CZK", to="2026-01-20")
    values = dd["drawdown_pct"]

    assert not values.empty
    assert values.notna().all()
    assert (values <= 0.0).all()
    assert (values < 0.0).any()


def test_drawdown_series_empty_ledger_returns_empty_frame_with_right_columns(
    conn: sqlite3.Connection,
) -> None:
    dd = read_api.drawdown_series(conn, display_ccy="CZK", to="2026-06-01")
    assert list(dd.columns) == ["date", "key", "drawdown_pct"]


def test_returns_xirr_annualized_pct_unchanged_after_interim_cashflows_extraction(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Refactor-safety regression: `returns()`'s scalar `xirr_annualized_pct`
    must be bit-for-bit unchanged now that its cashflow-building block lives
    in `_interim_cashflows()` instead of inline. This rebuilds the exact same
    cashflow list by hand (mirroring the pre-extraction code) and checks it
    against `returns()`'s own figure."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="REGRESSION",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=etf,
        date="2025-06-01",
        type=TxType.BUY,
        amount=500.0,
        quantity=5.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (
        ("2025-01-01", 100.0),
        ("2025-06-01", 100.0),
        ("2026-09-10", 130.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    for day in ("2025-01-01", "2025-06-01", "2026-09-10"):
        seed.fx(day, "CZK", 25.0)

    result = read_api.returns(
        conn, interval=Interval.ALL, as_of="2026-09-10", display_ccy="EUR"
    )
    assert result.xirr_annualized_pct is not None

    # Manual, pre-extraction-style rebuild of the exact same cashflow list.
    ledger = read_api.load_ledger(conn)
    series = read_api.value_series(conn, display_ccy="EUR", to="2026-09-10")
    frame = series.sort_values("date", kind="stable").reset_index(drop=True)
    end_ts = frame["date"].iloc[-1]
    start_ts = frame["date"].iloc[0]
    invested_tx = read_api._until(
        ledger.transactions, pd.Timestamp("2026-09-10").normalize()
    )
    invested_tx = invested_tx[
        invested_tx["type"].astype(str).isin({item.value for item in INVESTED_TYPES})
    ]
    fx_matrix = to_display_matrix(ledger.fx, daily_grid(start_ts, end_ts), "EUR")
    converted = convert_at_date(invested_tx, fx_matrix)
    cashflows = [
        (pd.Timestamp(row["date"]), float(row["amount_display"]))
        for _, row in converted.iterrows()
    ]
    cashflows.append((end_ts, float(total_value(frame).iloc[-1])))
    expected = xirr(cashflows)

    assert result.xirr_annualized_pct == expected


def test_xirr_trend_isolates_each_keys_own_transactions(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """A flow on one asset_class must not move another's trend points --
    spot-checked here against a manually-filtered scalar xirr() call
    (`returns(asset_class=...)`) for the ETF class."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="ISOLATE-ETF",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    stock = seed.asset(
        asset_class=AssetClass.STOCK,
        identifier="ISOLATE-STOCK",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    seed.tx(
        asset_id=stock,
        date="2025-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    # A large extra contribution to the STOCK leg only, mid-history -- must
    # not move the ETF key's own trend points.
    seed.tx(
        asset_id=stock,
        date="2025-06-01",
        type=TxType.BUY,
        amount=5000.0,
        quantity=50.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (
        ("2025-01-01", 100.0),
        ("2025-06-01", 100.0),
        ("2026-09-10", 130.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
        seed.price(asset_id=stock, date=day, close=close, currency="EUR")
    for day in ("2025-01-01", "2025-06-01", "2026-09-10"):
        seed.fx(day, "CZK", 25.0)

    trend = read_api.xirr_trend(
        conn, display_ccy="EUR", to="2026-09-10", by="asset_class"
    )
    etf_trend = trend[trend["key"] == "etf"].sort_values("date").reset_index(drop=True)
    stock_trend = (
        trend[trend["key"] == "stock"].sort_values("date").reset_index(drop=True)
    )
    assert not etf_trend.empty
    assert not stock_trend.empty

    early_date = etf_trend["date"].iloc[0]
    scalar = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of=str(early_date.date()),
        display_ccy="EUR",
        asset_class=AssetClass.ETF,
    )
    assert scalar.xirr_annualized_pct is not None
    assert etf_trend["xirr_pct"].iloc[0] == pytest.approx(scalar.xirr_annualized_pct)


def test_xirr_trend_gates_a_late_starting_key_on_its_own_inception(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """I-1 regression, end to end through the real per-key call: an ETF
    bought long ago and a stock bought only 57 days before ``to`` share one
    day grid (built from the ETF's own earliest transaction). Before the fix,
    the stock's key inherited that early grid start and could clear
    MIN_HISTORY_DAYS -- and fabricate an annualized figure -- from only 57
    real days of its own history; the scalar
    ``returns(asset_class=...)`` path already correctly returns ``None``
    for it."""
    etf = seed.asset(
        asset_class=AssetClass.ETF,
        identifier="OLDETF",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    stock = seed.asset(
        asset_class=AssetClass.STOCK,
        identifier="NEWSTOCK",
        currency="EUR",
        price_source=PriceSource.YFINANCE,
    )
    seed.tx(
        asset_id=etf,
        date="2024-01-01",
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    recent = (pd.Timestamp("2026-09-10") - pd.Timedelta(days=57)).date().isoformat()
    seed.tx(
        asset_id=stock,
        date=recent,
        type=TxType.BUY,
        amount=1000.0,
        quantity=10.0,
        price=100.0,
        currency="EUR",
    )
    for day, close in (
        ("2024-01-01", 100.0),
        (recent, 100.0),
        ("2026-09-10", 130.0),
    ):
        seed.price(asset_id=etf, date=day, close=close, currency="EUR")
    for day, close in ((recent, 100.0), ("2026-09-10", 200.0)):
        seed.price(asset_id=stock, date=day, close=close, currency="EUR")
    for day in ("2024-01-01", recent, "2026-09-10"):
        seed.fx(day, "CZK", 25.0)

    trend = read_api.xirr_trend(
        conn, display_ccy="EUR", to="2026-09-10", by="asset_class"
    )
    etf_trend = trend[trend["key"] == "etf"]
    stock_trend = trend[trend["key"] == "stock"]

    assert not etf_trend.empty  # long real history, clears the gate
    assert stock_trend.empty  # only 57 days of its OWN history -- must omit

    scalar = read_api.returns(
        conn,
        interval=Interval.ALL,
        as_of="2026-09-10",
        display_ccy="EUR",
        asset_class=AssetClass.STOCK,
    )
    assert scalar.xirr_annualized_pct is None


def test_xirr_trend_empty_ledger_returns_empty_frame(
    conn: sqlite3.Connection,
) -> None:
    result = read_api.xirr_trend(conn, display_ccy="CZK", to="2026-06-01")
    assert list(result.columns) == ["date", "key", "xirr_pct"]
