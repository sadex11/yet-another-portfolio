from __future__ import annotations

from datetime import date
from pathlib import Path

from yap.core import read_api
from yap.core.analytics.status import data_status
from yap.core.db.connection import connect
from yap.core.db.schema import ensure_schema
from yap.core.models import AssetClass


def test_it_counts_transactions_and_names_snapshot_assets(tmp_path: Path) -> None:
    conn = connect(tmp_path / "yap.db")
    ensure_schema(conn)
    read_api.add_value_snapshot(
        conn,
        asset_class=AssetClass.FUND,
        identifier="PENSION",
        date="2026-03-31",
        value=1000.0,
        currency="CZK",
    )

    status = data_status(conn, date(2026, 4, 2))
    conn.close()

    assert status["assets_by_class"] == {"fund": 1}
    assert status["newest_price_date"] == "2026-03-31"
    assert status["valued_by_snapshot"] == [
        {
            "identifier": "PENSION",
            "asset_class": "fund",
            "last_price_date": "2026-03-31",
        }
    ]
    assert status["without_price_source"] == []
