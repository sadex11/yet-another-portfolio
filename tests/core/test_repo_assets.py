"""Assets are created once and never silently rewritten."""

import json
import sqlite3

import pytest

from yap.core.db.connection import connect
from yap.core.models import AssetClass, NewAsset, PriceSource
from yap.core.repositories import assets

from tests.core.conftest import Seeder


def test_get_or_create_inserts_once_and_returns_the_same_id(
    conn: sqlite3.Connection,
) -> None:
    new = NewAsset(
        asset_class=AssetClass.ETF,
        identifier="WRLD.DE",
        currency="EUR",
        isin="XX0000000017",
        name="iShares Core S&P 500",
        price_source=PriceSource.JUSTETF,
        source_ref="https://example.invalid/wrld",
        extra={"kind": "core"},
    )

    first = assets.get_or_create(conn, new)
    second = assets.get_or_create(conn, new)

    assert first == second
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1


def test_get_or_create_never_overwrites_existing_fields(
    conn: sqlite3.Connection,
) -> None:
    asset_id = assets.get_or_create(
        conn,
        NewAsset(
            asset_class=AssetClass.STOCK,
            identifier="EBS.VI",
            currency="EUR",
            name="Erste Group",
            isin="XX0000000116",
        ),
    )

    # A poorer later record for the same identity must not degrade the row.
    assets.get_or_create(
        conn,
        NewAsset(
            asset_class=AssetClass.STOCK,
            identifier="EBS.VI",
            currency="CZK",
            name=None,
        ),
    )

    stored = conn.execute(
        "SELECT currency, name, isin FROM assets WHERE id = ?", (asset_id,)
    ).fetchone()
    assert stored["currency"] == "EUR"
    assert stored["name"] == "Erste Group"
    assert stored["isin"] == "XX0000000116"


def test_losing_the_insert_race_returns_the_winner_row_instead_of_raising(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interleave a second writer between this one's decision and its write.

    The hook fires inside ``get_or_create`` on connection A, just before A's
    own INSERT: connection B creates the asset first, so A is the loser of the
    race. A must absorb that and return B's id. (A read-then-insert
    implementation raises IntegrityError at this exact point instead.)
    """
    other = connect()
    winner: list[int] = []
    real_insert = assets._insert_new

    def insert_after_a_concurrent_writer_wins(
        connection: sqlite3.Connection, new: NewAsset
    ) -> None:
        monkeypatch.setattr(assets, "_insert_new", real_insert)
        winner.append(
            assets.get_or_create(
                other,
                NewAsset(
                    asset_class=new.asset_class,
                    identifier=new.identifier,
                    currency="CZK",
                    name="Bitcoin",
                ),
            )
        )
        real_insert(connection, new)

    monkeypatch.setattr(assets, "_insert_new", insert_after_a_concurrent_writer_wins)
    try:
        loser = assets.get_or_create(
            conn,
            NewAsset(
                asset_class=AssetClass.CRYPTO,
                identifier="BTC",
                currency="EUR",
                name="something else",
            ),
        )
    finally:
        other.close()

    assert winner == [loser]
    stored = conn.execute(
        "SELECT COUNT(*) AS n, MIN(currency) AS currency, MIN(name) AS name FROM assets"
    ).fetchone()
    assert stored["n"] == 1
    assert stored["currency"] == "CZK"
    assert stored["name"] == "Bitcoin"


def test_a_row_that_breaks_a_constraint_fails_where_it_happens(
    conn: sqlite3.Connection,
) -> None:
    """The conflict target is the identity index, so nothing else is swallowed.

    ``INSERT OR IGNORE`` would drop the NOT NULL violation too, and the lookup
    that follows would then report a missing row -- a buggy caller's invalid
    asset arriving dressed as a lost race.
    """
    invalid = NewAsset(
        asset_class=AssetClass.CRYPTO,
        identifier="ETH",
        currency=None,  # type: ignore[arg-type]  # what a buggy caller passes
    )

    with pytest.raises(sqlite3.IntegrityError, match="NOT NULL"):
        assets.get_or_create(conn, invalid)

    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 0


def test_an_unknown_asset_class_fails_rather_than_vanishing(
    conn: sqlite3.Connection,
) -> None:
    invalid = NewAsset(
        asset_class="commodity",  # type: ignore[arg-type]
        identifier="GOLD",
        currency="EUR",
    )

    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        assets.get_or_create(conn, invalid)


def test_the_same_identifier_in_another_class_is_a_separate_asset(
    conn: sqlite3.Connection,
) -> None:
    etf = assets.get_or_create(
        conn, NewAsset(asset_class=AssetClass.ETF, identifier="X", currency="EUR")
    )
    fund = assets.get_or_create(
        conn, NewAsset(asset_class=AssetClass.FUND, identifier="X", currency="CZK")
    )

    assert etf != fund


def test_extra_defaults_to_an_empty_json_object(conn: sqlite3.Connection) -> None:
    asset_id = assets.get_or_create(
        conn,
        NewAsset(asset_class=AssetClass.BOND, identifier="S-24 02", currency="CZK"),
    )

    raw = conn.execute("SELECT extra FROM assets WHERE id = ?", (asset_id,)).fetchone()[
        0
    ]
    assert json.loads(raw) == {}


def test_list_assets_returns_typed_rows_with_parsed_extra(
    conn: sqlite3.Connection,
) -> None:
    assets.get_or_create(
        conn,
        NewAsset(
            asset_class=AssetClass.FUND,
            identifier="XX0000000066",
            currency="CZK",
            isin="XX0000000066",
            name="Fund Shop korporátních bond_shopů",
            price_source=PriceSource("fund_shop"),
            extra={"kind": "mutual"},
        ),
    )
    assets.get_or_create(
        conn, NewAsset(asset_class=AssetClass.ETF, identifier="ABCD", currency="EUR")
    )

    everything = assets.list_assets(conn)
    only_funds = assets.list_assets(conn, AssetClass.FUND)

    assert len(everything) == 2
    assert len(only_funds) == 1
    fund = only_funds[0]
    assert fund.asset_class is AssetClass.FUND
    assert fund.price_source is PriceSource("fund_shop")
    assert fund.extra == {"kind": "mutual"}
    assert fund.created_at


def test_fetch_returns_a_frame_ordered_by_class_then_identifier(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    seed.asset(asset_class=AssetClass.STOCK, identifier="KOMB.PR", currency="CZK")
    seed.asset(asset_class=AssetClass.ETF, identifier="XDWT.DE", currency="EUR")
    seed.asset(asset_class=AssetClass.ETF, identifier="ABCD", currency="EUR")

    frame = assets.fetch(conn)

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
    ]
    assert list(frame["identifier"]) == ["ABCD", "XDWT.DE", "KOMB.PR"]
    assert list(assets.fetch(conn, AssetClass.STOCK)["identifier"]) == ["KOMB.PR"]


def test_fetch_on_an_empty_database_still_has_the_columns(
    conn: sqlite3.Connection,
) -> None:
    frame = assets.fetch(conn)

    assert frame.empty
    assert "identifier" in frame.columns


def test_update_fields_writes_only_the_named_columns(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset(identifier="XX0000000108", currency="EUR")

    assets.update_fields(
        conn,
        asset_id,
        isin="XX0000000108",
        name="Fund House Funds",
        price_source=PriceSource("fund_shop"),
        extra={"kind": "mutual"},
    )

    stored = conn.execute(
        "SELECT isin, name, price_source, currency, extra FROM assets WHERE id = ?",
        (asset_id,),
    ).fetchone()
    assert stored["isin"] == "XX0000000108"
    assert stored["name"] == "Fund House Funds"
    assert stored["price_source"] == "fund_shop"
    assert stored["currency"] == "EUR"
    assert json.loads(stored["extra"]) == {"kind": "mutual"}


def test_update_fields_rejects_unknown_columns(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    with pytest.raises(ValueError, match="asset_class"):
        assets.update_fields(conn, asset_id, asset_class="stock")
    with pytest.raises(ValueError, match="identifier"):
        assets.update_fields(conn, asset_id, identifier="OTHER")


def test_update_fields_rejects_an_unknown_asset_id(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    with pytest.raises(LookupError, match=f"no asset with id {asset_id + 1}"):
        assets.update_fields(conn, asset_id + 1, name="ghost")


def test_update_fields_with_nothing_to_do_is_a_no_op(
    conn: sqlite3.Connection, seed: Seeder
) -> None:
    asset_id = seed.asset()

    assets.update_fields(conn, asset_id)

    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
