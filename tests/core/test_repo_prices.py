"""Daily closes: upsert, window replacement, coverage and the read frames."""

import sqlite3

import pytest

from yap.core.db.connection import transaction
from yap.core.models import Coverage, PricePoint
from yap.core.repositories import prices

from tests.core.conftest import Seeder


def test_upsert_many_writes_the_days_it_was_given(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    written = prices.upsert_many(
        conn,
        [
            PricePoint(asset_id, "2026-09-09", 100.0, "EUR", "yfinance"),
            PricePoint(asset_id, "2026-09-10", 101.0, "EUR", "yfinance"),
        ],
    )

    assert written == 2
    stored = {
        str(row["date"]): row["close"]
        for row in conn.execute("SELECT date, close FROM prices ORDER BY date")
    }
    assert stored == {"2026-09-09": 100.0, "2026-09-10": 101.0}


def test_upsert_without_replace_from_keeps_the_stored_close(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=100.0, source="yfinance")

    written = prices.upsert_many(
        conn,
        [
            PricePoint(asset_id, "2026-09-09", 102.5, "EUR", "justetf"),
            PricePoint(asset_id, "2026-09-10", 101.0, "EUR", "justetf"),
        ],
    )

    # Only the new day was written; the stored close is not rewritten.
    assert written == 1
    stored = {
        str(row["date"]): (row["close"], row["source"])
        for row in conn.execute("SELECT date, close, source FROM prices ORDER BY date")
    }
    assert stored == {
        "2026-09-09": (100.0, "yfinance"),
        "2026-09-10": (101.0, "justetf"),
    }


def test_a_batch_of_days_already_stored_writes_nothing(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-10", close=2.0)

    written = prices.upsert_many(
        conn,
        [
            PricePoint(asset_id, "2026-09-09", 5.0, "EUR", "yfinance"),
            PricePoint(asset_id, "2026-09-10", 6.0, "EUR", "yfinance"),
        ],
    )

    assert written == 0
    assert [row["close"] for row in conn.execute("SELECT close FROM prices")] == [
        1.0,
        2.0,
    ]


def test_replace_from_revises_the_window_but_not_the_days_before_it(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-01", close=1.0, source="yfinance")
    seed.price(asset_id=asset_id, date="2026-09-08", close=2.0, source="yfinance")

    written = prices.upsert_many(
        conn,
        [
            PricePoint(asset_id, "2026-09-01", 11.0, "EUR", "justetf"),
            PricePoint(asset_id, "2026-09-08", 22.0, "EUR", "justetf"),
            PricePoint(asset_id, "2026-09-09", 33.0, "EUR", "justetf"),
        ],
        replace_from="2026-09-08",
    )

    stored = {
        str(row["date"]): (row["close"], row["source"])
        for row in conn.execute("SELECT date, close, source FROM prices ORDER BY date")
    }
    assert stored == {
        # Before the window: the stored close wins.
        "2026-09-01": (1.0, "yfinance"),
        # The boundary day itself is inside the window and is revised.
        "2026-09-08": (22.0, "justetf"),
        "2026-09-09": (33.0, "justetf"),
    }
    # The skipped point before the window is not counted.
    assert written == 2


def test_replace_until_closes_the_window_at_the_top(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """Revising one day must leave the days after it exactly as they were."""
    asset_id = seed.asset()
    for day, close in (("2026-09-08", 1.0), ("2026-09-09", 2.0), ("2026-09-10", 3.0)):
        seed.price(asset_id=asset_id, date=day, close=close, source="yfinance")

    written = prices.upsert_many(
        conn,
        [PricePoint(asset_id, "2026-09-09", 22.0, "EUR", "manual")],
        replace_from="2026-09-09",
        replace_until="2026-09-09",
    )

    assert written == 1
    stored = {
        str(row["date"]): row["close"]
        for row in conn.execute("SELECT date, close FROM prices ORDER BY date")
    }
    assert stored == {"2026-09-08": 1.0, "2026-09-09": 22.0, "2026-09-10": 3.0}


def test_replace_until_without_a_lower_bound_is_refused(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-08", close=1.0)

    with pytest.raises(ValueError, match="replace_until"):
        prices.upsert_many(
            conn,
            [PricePoint(asset_id, "2026-09-09", 2.0, "EUR", "manual")],
            replace_until="2026-09-09",
        )

    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1


def test_in_transaction_writes_on_the_callers_transaction(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    with transaction(conn) as active:
        prices.upsert_many(
            active,
            [PricePoint(asset_id, "2026-09-09", 2.0, "EUR", "manual")],
            in_transaction=True,
        )
        assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1

    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1


def test_in_transaction_rolls_back_with_the_caller(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """The snapshot writer creates an asset and a close; neither may outlive
    the other."""
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=1.0)

    with pytest.raises(RuntimeError):
        with transaction(conn) as active:
            prices.upsert_many(
                active,
                [PricePoint(asset_id, "2026-09-09", 2.0, "EUR", "manual")],
                replace_from="2026-09-09",
                replace_until="2026-09-09",
                in_transaction=True,
            )
            raise RuntimeError("the caller failed after the write")

    assert conn.execute("SELECT close FROM prices").fetchone()[0] == pytest.approx(1.0)


def test_replace_from_refreshes_fetched_at_of_a_revised_close(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-10", close=1.0)
    conn.execute("UPDATE prices SET fetched_at = '2000-01-01 00:00:00'")

    prices.upsert_many(
        conn,
        [PricePoint(asset_id, "2026-09-10", 2.0, "EUR", "yfinance")],
        replace_from="2026-09-10",
    )

    row = conn.execute("SELECT close, fetched_at FROM prices").fetchone()
    assert row["close"] == pytest.approx(2.0)
    assert row["fetched_at"] != "2000-01-01 00:00:00"


def test_duplicate_points_in_one_batch_keep_the_last(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    written = prices.upsert_many(
        conn,
        [
            PricePoint(asset_id, "2026-09-10", 1.0, "EUR", "a"),
            PricePoint(asset_id, "2026-09-10", 2.0, "EUR", "b"),
        ],
    )

    assert written == 1
    assert conn.execute("SELECT close FROM prices").fetchone()[0] == pytest.approx(2.0)


def test_replace_from_clears_the_window_before_writing(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    other = seed.asset(identifier="OTHER")
    for day in ("2026-09-07", "2026-09-08", "2026-09-09"):
        seed.price(asset_id=asset_id, date=day, close=1.0)
    seed.price(asset_id=other, date="2026-09-08", close=9.0)

    prices.upsert_many(
        conn,
        [PricePoint(asset_id, "2026-09-09", 5.0, "EUR", "justetf")],
        replace_from="2026-09-08",
    )

    kept = {
        str(row["date"]): row["close"]
        for row in conn.execute(
            "SELECT date, close FROM prices WHERE asset_id = ? ORDER BY date",
            (asset_id,),
        )
    }
    # The boundary day itself is replaced (>=), the day before it survives.
    assert kept == {"2026-09-07": 1.0, "2026-09-09": 5.0}
    # Another asset's window is untouched.
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM prices WHERE asset_id = ?", (other,)
        ).fetchone()[0]
        == 1
    )


def test_replace_from_with_no_points_writes_and_deletes_nothing(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-08", close=1.0)

    assert prices.upsert_many(conn, [], replace_from="2026-01-01") == 0
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 1


def test_a_failing_batch_leaves_the_window_alone(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-10", close=2.0)
    missing_asset = asset_id + 999

    with pytest.raises(sqlite3.IntegrityError):
        prices.upsert_many(
            conn,
            [
                PricePoint(asset_id, "2026-09-10", 5.0, "EUR", "yfinance"),
                PricePoint(missing_asset, "2026-09-10", 5.0, "EUR", "yfinance"),
            ],
            replace_from="2026-09-09",
        )

    # Neither the delete nor the first insert survived the rollback.
    stored = {
        str(row["date"]): row["close"]
        for row in conn.execute("SELECT date, close FROM prices ORDER BY date")
    }
    assert stored == {"2026-09-09": 1.0, "2026-09-10": 2.0}


def test_coverage_reports_the_first_and_last_day(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    empty = seed.asset(identifier="EMPTY")
    seed.price(asset_id=asset_id, date="2025-01-02", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-10", close=2.0)

    assert prices.coverage(conn, asset_id) == Coverage(
        first="2025-01-02", last="2026-09-10"
    )
    assert prices.coverage(conn, empty) == Coverage(first=None, last=None)


def test_fetch_filters_by_asset_and_date(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    first = seed.asset(identifier="A")
    second = seed.asset(identifier="B")
    seed.price(asset_id=first, date="2026-09-08", close=1.0)
    seed.price(asset_id=first, date="2026-09-10", close=2.0)
    seed.price(asset_id=second, date="2026-09-10", close=3.0)

    everything = prices.fetch(conn)
    filtered = prices.fetch(conn, asset_ids=[first], since="2026-09-09")

    assert list(everything.columns) == list(prices.FETCH_COLUMNS)
    assert len(everything) == 3
    assert list(filtered["close"]) == [2.0]
    assert prices.fetch(conn, asset_ids=[]).empty


def test_fetch_since_includes_its_own_day(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-08", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-09", close=2.0)

    frame = prices.fetch(conn, since="2026-09-09")

    assert list(frame["date"]) == ["2026-09-09"]


def test_fetch_on_an_empty_database_still_has_the_columns(
    conn: sqlite3.Connection,
) -> None:
    frame = prices.fetch(conn)

    assert frame.empty
    assert list(frame.columns) == list(prices.FETCH_COLUMNS)
    assert list(prices.latest(conn).columns) == list(prices.FETCH_COLUMNS)


def test_latest_returns_one_row_per_asset_at_or_before_as_of(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    first = seed.asset(identifier="A")
    second = seed.asset(identifier="B")
    seed.price(asset_id=first, date="2026-09-08", close=1.0)
    seed.price(asset_id=first, date="2026-09-10", close=2.0)
    seed.price(asset_id=second, date="2026-09-09", close=3.0)

    at_today = prices.latest(conn, as_of="2026-09-10")
    at_ninth = prices.latest(conn, as_of="2026-09-09")

    # ``as_of`` is inclusive: the ninth's own close is the latest on the ninth.
    assert dict(zip(at_today["asset_id"], at_today["close"], strict=True)) == {
        first: 2.0,
        second: 3.0,
    }
    assert dict(zip(at_ninth["asset_id"], at_ninth["close"], strict=True)) == {
        first: 1.0,
        second: 3.0,
    }
    assert list(prices.latest(conn, asset_ids=[second])["asset_id"]) == [second]


def test_newest_date_count_and_fetched_at_back_the_cache_key(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    """``read_api.sync_version`` and ``newest_close`` hold no SQL of their own."""
    assert prices.newest_date(conn) is None
    assert prices.newest_fetched_at(conn) is None
    assert prices.count(conn) == 0

    asset_id = seed.asset()
    seed.price(asset_id=asset_id, date="2026-09-09", close=1.0)
    seed.price(asset_id=asset_id, date="2026-09-11", close=2.0)

    assert prices.newest_date(conn) == "2026-09-11"
    assert prices.count(conn) == 2
    assert prices.newest_fetched_at(conn) is not None
