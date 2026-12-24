"""EUR-based daily rates: upsert, coverage and reads."""

import sqlite3

import pytest

from yap.core.models import Coverage, FxRate
from yap.core.repositories import fx

from tests.core.conftest import Seeder


def test_upsert_many_writes_the_days_it_was_given(conn: sqlite3.Connection) -> None:
    written = fx.upsert_many(
        conn,
        [
            FxRate(date="2026-09-09", quote="CZK", rate=25.0, source="frankfurter"),
            FxRate(date="2026-09-10", quote="CZK", rate=25.1, source="frankfurter"),
        ],
    )

    assert written == 2
    stored = {
        str(row["date"]): (row["base"], row["rate"], row["source"])
        for row in conn.execute("SELECT date, base, rate, source FROM fx_rates")
    }
    assert stored == {
        "2026-09-09": ("EUR", 25.0, "frankfurter"),
        "2026-09-10": ("EUR", 25.1, "frankfurter"),
    }


def test_a_re_fetched_day_overwrites_the_stored_rate(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-10", "CZK", 25.1, source="frankfurter")

    written = fx.upsert_many(
        conn, [FxRate(date="2026-09-10", quote="CZK", rate=25.2, source="cnb")]
    )

    assert written == 1
    row = conn.execute(
        "SELECT rate, source FROM fx_rates WHERE date = '2026-09-10'"
    ).fetchone()
    assert row["rate"] == pytest.approx(25.2)
    assert row["source"] == "cnb"


def test_re_fetching_unchanged_days_still_counts_them(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-09", "CZK", 25.0, source="ecb")
    seed.fx("2026-09-10", "CZK", 25.1, source="ecb")

    # Every row given is written, changed or not, so the count is the window
    # refreshed rather than the days that moved.
    written = fx.upsert_many(
        conn,
        [
            FxRate(date="2026-09-09", quote="CZK", rate=25.0, source="ecb"),
            FxRate(date="2026-09-10", quote="CZK", rate=25.1, source="ecb"),
        ],
    )

    assert written == 2


def test_duplicates_inside_one_batch_keep_the_last(conn: sqlite3.Connection) -> None:
    written = fx.upsert_many(
        conn,
        [
            FxRate(date="2026-09-10", quote="USD", rate=1.10, source="a"),
            FxRate(date="2026-09-10", quote="USD", rate=1.11, source="b"),
        ],
    )

    assert written == 1
    assert conn.execute("SELECT rate FROM fx_rates").fetchone()[0] == pytest.approx(
        1.11
    )


def test_an_empty_batch_writes_nothing(conn: sqlite3.Connection) -> None:
    assert fx.upsert_many(conn, []) == 0
    assert not conn.in_transaction


def test_a_non_positive_rate_is_rejected(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        fx.upsert_many(
            conn, [FxRate(date="2026-09-10", quote="CZK", rate=0.0, source="x")]
        )


def test_a_non_eur_base_is_rejected(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        fx.upsert_many(
            conn,
            [
                FxRate(
                    date="2026-09-10",
                    base="USD",
                    quote="CZK",
                    rate=23.0,
                    source="x",
                )
            ],
        )


def test_a_rejected_batch_leaves_the_stored_rates_alone(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-10", "CZK", 25.1, source="ecb")

    with pytest.raises(sqlite3.IntegrityError):
        fx.upsert_many(
            conn,
            [
                FxRate(date="2026-09-10", quote="CZK", rate=25.9, source="cnb"),
                FxRate(date="2026-09-10", quote="USD", rate=-1.0, source="cnb"),
            ],
        )

    # The overwrite of the good row rolled back with the bad one.
    stored = list(conn.execute("SELECT quote, rate, source FROM fx_rates"))
    assert [(row["quote"], row["rate"], row["source"]) for row in stored] == [
        ("CZK", 25.1, "ecb")
    ]
    assert not conn.in_transaction


def test_coverage_is_per_quote(conn: sqlite3.Connection, seed: Seeder) -> None:
    seed.fx("1999-01-04", "CZK", 35.0)
    seed.fx("2026-09-10", "CZK", 25.1)
    seed.fx("2026-09-10", "USD", 1.1)

    assert fx.coverage(conn, "CZK") == Coverage(first="1999-01-04", last="2026-09-10")
    assert fx.coverage(conn, "USD") == Coverage(first="2026-09-10", last="2026-09-10")
    assert fx.coverage(conn, "PLN") == Coverage(first=None, last=None)


def test_fetch_filters_and_orders(conn: sqlite3.Connection, seed: Seeder) -> None:
    seed.fx("2026-09-09", "USD", 1.10)
    seed.fx("2026-09-10", "CZK", 25.1)
    seed.fx("2026-09-10", "USD", 1.11)

    everything = fx.fetch(conn)
    recent = fx.fetch(conn, since="2026-09-10")
    only_usd = fx.fetch(conn, quotes=["USD"])

    assert list(everything.columns) == list(fx.FETCH_COLUMNS)
    assert list(everything["quote"]) == ["USD", "CZK", "USD"]
    assert set(everything["base"]) == {"EUR"}
    assert len(recent) == 2
    assert list(only_usd["rate"]) == [1.10, 1.11]


def test_fetch_since_includes_its_own_day(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-08", "CZK", 25.0)
    seed.fx("2026-09-09", "CZK", 25.1)

    frame = fx.fetch(conn, since="2026-09-09")

    assert list(frame["date"]) == ["2026-09-09"]


def test_fetch_for_no_quotes_at_all_returns_nothing(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-10", "CZK", 25.1)

    frame = fx.fetch(conn, quotes=[])

    assert frame.empty
    assert list(frame.columns) == list(fx.FETCH_COLUMNS)


def test_fetch_on_an_empty_database_still_has_the_columns(
    conn: sqlite3.Connection,
) -> None:
    frame = fx.fetch(conn)

    assert frame.empty
    assert list(frame.columns) == list(fx.FETCH_COLUMNS)


def test_quotes_lists_the_currencies_held(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.fx("2026-09-10", "PLN", 4.3)
    seed.fx("2026-09-09", "CZK", 25.0)
    seed.fx("2026-09-10", "CZK", 25.1)

    assert fx.quotes(conn) == ["CZK", "PLN"]
    assert fx.BASE_CURRENCY == "EUR"


def test_count_totals_every_stored_rate(conn: sqlite3.Connection, seed: Seeder) -> None:
    assert fx.count(conn) == 0

    seed.fx("2026-09-09", "CZK", 25.0)
    seed.fx("2026-09-10", "CZK", 25.1)

    assert fx.count(conn) == 2
