"""Share splits: adjusting the ledger, detecting a rescaled history, storing."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from yap.core import read_api
from yap.core.db.connection import connect
from yap.core.db.migrations import apply_migrations, current_version
from yap.core.db.schema import SCHEMA_VERSION
from yap.core.metrics.splits import (
    adjust_for_splits,
    detect_rescale,
    split_ratio,
)
from yap.core.models import PriceSource, TxType
from yap.core.repositories import splits as splits_repo
from tests.core.conftest import Seeder


def _tx(rows: list[tuple[int, str, float | None, float | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["asset_id", "date", "quantity", "price"]).assign(
        amount=-100.0
    )


def _splits(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["asset_id", "date", "ratio"])


# --- adjust_for_splits -------------------------------------------------------


def test_trades_before_the_ex_date_are_put_into_new_units() -> None:
    tx = _tx(
        [
            (1, "2026-10-12", 0.08, 372.5),  # before: adjusted
            (1, "2026-10-26", 8.0, 4.4),  # on the ex-date: already new units
            (1, "2026-11-02", 10.0, 4.5),  # after: untouched
            (2, "2026-10-12", 3.0, 50.0),  # another asset: untouched
        ]
    )

    adjusted = adjust_for_splits(tx, _splits([(1, "2026-10-26", 80.0)]))

    assert adjusted["quantity"].tolist() == pytest.approx([6.4, 8.0, 10.0, 3.0])
    assert adjusted["price"].tolist() == pytest.approx([4.65625, 4.4, 4.5, 50.0])
    # Cash is cash: a split does not move a single crown.
    assert adjusted["amount"].tolist() == tx["amount"].tolist()


def test_successive_splits_compound_and_reverse_splits_divide() -> None:
    tx = _tx([(1, "2020-01-01", 1.0, 100.0), (1, "2022-01-01", 1.0, 100.0)])

    adjusted = adjust_for_splits(
        tx, _splits([(1, "2021-01-01", 4.0), (1, "2023-01-01", 0.1)])
    )

    assert adjusted["quantity"].tolist() == pytest.approx([0.4, 0.1])
    assert adjusted["price"].tolist() == pytest.approx([250.0, 1000.0])


def test_rows_without_quantity_keep_it_missing() -> None:
    tx = _tx([(1, "2020-01-01", None, None)])

    adjusted = adjust_for_splits(tx, _splits([(1, "2021-01-01", 4.0)]))

    assert adjusted["quantity"].isna().all()
    assert adjusted["price"].isna().all()


def test_no_splits_returns_the_frame_unchanged() -> None:
    tx = _tx([(1, "2020-01-01", 1.0, 100.0)])

    assert adjust_for_splits(tx, _splits([])) is tx
    assert adjust_for_splits(tx, _splits([(9, "2021-01-01", 2.0)])) is tx


# --- detect_rescale ----------------------------------------------------------


def _days(start: str, count: int) -> list[str]:
    return [day.strftime("%Y-%m-%d") for day in pd.date_range(start, periods=count)]


def test_a_history_rescaled_by_a_split_is_detected_with_its_ex_date() -> None:
    """The ABCD case: old units stored up to the split, new units after it,
    and the source now quoting everything in new units."""
    before, after = _days("2026-10-01", 25), _days("2026-10-26", 10)
    fetched = {day: 4.5 for day in before + after}
    stored = {day: 4.5 * 80 for day in before} | {day: 4.5 for day in after}

    rescale = detect_rescale(stored, fetched)

    assert rescale is not None
    assert rescale.ratio == 80
    assert rescale.factor == pytest.approx(80)
    assert rescale.ex_date == "2026-10-26"
    assert rescale.days == 25


def test_a_rescale_survives_bad_prints_on_the_source() -> None:
    before, after = _days("2026-10-01", 25), _days("2026-10-26", 10)
    fetched = {day: 4.5 for day in before + after}
    stored = {day: 360.0 for day in before} | {day: 4.5 for day in after}
    fetched[after[0]] = 3.54  # one bad print on each side of the split
    stored[after[1]] = 3.54

    rescale = detect_rescale(stored, fetched)

    assert rescale is not None
    assert rescale.ratio == 80
    assert rescale.ex_date == after[0]


def test_a_split_after_everything_stored_dates_from_the_first_new_day() -> None:
    stored = {day: 300.0 for day in _days("2026-10-01", 10)}
    fetched = {day: 3.0 for day in _days("2026-10-01", 14)}

    rescale = detect_rescale(stored, fetched)

    assert rescale is not None
    assert rescale.ratio == 100
    assert rescale.ex_date == "2026-10-11"


def test_a_reverse_split_has_a_ratio_below_one() -> None:
    days = _days("2026-01-01", 10)

    rescale = detect_rescale(
        {day: 2.0 for day in days[:5]} | {day: 20.0 for day in days[5:]},
        {day: 20.0 for day in days},
    )

    assert rescale is not None
    assert rescale.ratio == pytest.approx(0.1)


@pytest.mark.parametrize(
    "stored_close",
    [
        pytest.param(101.0, id="revised-within-tolerance"),
        pytest.param(100.0, id="identical"),
    ],
)
def test_an_agreeing_history_is_no_rescale(stored_close: float) -> None:
    days = _days("2026-01-01", 30)

    assert (
        detect_rescale({d: stored_close for d in days}, {d: 100.0 for d in days})
        is None
    )


def test_two_bad_prints_are_not_a_rescale() -> None:
    days = _days("2026-01-01", 30)
    stored = {day: 100.0 for day in days} | {days[3]: 80.0, days[9]: 80.0}

    assert detect_rescale(stored, {day: 100.0 for day in days}) is None


def test_a_history_revised_by_scattered_factors_is_not_a_rescale() -> None:
    days = _days("2026-01-01", 10)
    stored = {day: 100.0 * (1.1 + 0.1 * index) for index, day in enumerate(days)}

    assert detect_rescale(stored, {day: 100.0 for day in days}) is None


def test_an_unexplained_factor_is_reported_without_a_ratio() -> None:
    days = _days("2026-01-01", 10)
    rescale = detect_rescale(
        {day: 120.0 for day in days[:5]}, {day: 100.0 for day in days}
    )

    assert rescale is not None
    assert rescale.ratio is None


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (79.97, 80.0),
        (2.0, 2.0),
        (1.5, 1.5),
        (1.25, 1.25),
        (0.1002, 0.1),
        (0.6667, 2 / 3),
        (1.2, None),
        (37.3, None),
    ],
)
def test_split_ratio_snaps_to_a_small_fraction(
    factor: float, expected: float | None
) -> None:
    ratio = split_ratio(factor)
    if expected is None:
        assert ratio is None
    else:
        assert ratio == pytest.approx(expected)


# --- repository and schema ---------------------------------------------------


def test_the_repository_adds_lists_and_deletes(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(identifier="ABCD")
    split = splits_repo.Split(asset_id=etf, date="2026-10-26", ratio=80.0, source="x")

    assert splits_repo.add(conn, split) is True
    assert splits_repo.add(conn, split) is False, "an existing split is kept"
    frame = splits_repo.fetch(conn, asset_ids=[etf])
    assert frame[["date", "ratio"]].values.tolist() == [["2026-10-26", 80.0]]
    assert splits_repo.fetch(conn, asset_ids=[]).empty

    assert splits_repo.delete(conn, etf, "2026-10-26") is True
    assert splits_repo.delete(conn, etf, "2026-10-26") is False
    assert splits_repo.fetch(conn).empty


@pytest.mark.parametrize("ratio", [1.0, 0.0, -2.0])
def test_a_ratio_that_is_no_split_is_refused(
    conn: sqlite3.Connection, seed: Seeder, ratio: float
) -> None:
    etf = seed.asset(identifier="ABCD")

    with pytest.raises(sqlite3.IntegrityError):
        splits_repo.add(
            conn,
            splits_repo.Split(asset_id=etf, date="2026-10-26", ratio=ratio, source="x"),
        )


def test_a_v1_database_gains_the_splits_table_on_migration(tmp_path: Path) -> None:
    conn = connect(tmp_path / "v1.db")
    try:
        conn.execute(
            "CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT)"
        )
        conn.execute("INSERT INTO schema_version (version) VALUES (1)")
        assert splits_repo.fetch(conn).empty, "no table reads as no splits"

        apply_migrations(conn)

        assert current_version(conn) == SCHEMA_VERSION
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        assert "splits" in tables
    finally:
        conn.close()


# --- read side ---------------------------------------------------------------


def test_positions_value_a_split_holding_in_new_units(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Bought in old units at 350, priced after a 1:80 split at 4.70."""
    etf = seed.asset(identifier="ABCD", price_source=PriceSource.JUSTETF)
    seed.tx(
        asset_id=etf,
        date="2026-10-12",
        type=TxType.BUY,
        amount=700.0,
        quantity=2.0,
        price=350.0,
    )
    seed.price(asset_id=etf, date="2026-10-12", close=350.0 / 80, currency="EUR")
    seed.price(asset_id=etf, date="2026-11-09", close=4.70, currency="EUR")
    seed.fx(date="2026-10-12", quote="CZK", rate=25.0)
    seed.fx(date="2026-11-09", quote="CZK", rate=25.0)
    splits_repo.add(
        conn, splits_repo.Split(asset_id=etf, date="2026-10-26", ratio=80.0, source="x")
    )

    frame = read_api.positions(conn, as_of="2026-11-09", display_ccy="EUR")
    row = frame.set_index("identifier").loc["ABCD"]

    assert row["quantity"] == pytest.approx(160.0)
    assert row["value"] == pytest.approx(160 * 4.70)
    assert row["net_invested"] == pytest.approx(700.0)
    # The ledger as recorded is untouched: transactions() shows broker units.
    recorded = read_api.transactions(conn, asset_id=etf)
    assert recorded["quantity"].tolist() == [2.0]

    markers = read_api.price_series(
        conn, asset_id=etf, display_ccy="EUR", from_="2026-10-12", to="2026-11-09"
    ).dropna(subset=["buy_quantity"])
    assert markers["buy_quantity"].tolist() == pytest.approx([160.0])
    assert markers["buy_price"].tolist() == pytest.approx([350.0 / 80])
