from __future__ import annotations

from streamlit.testing.v1 import AppTest

from tests.ui.fakes import FakeReadApi


def _app(slug: str, api: "FakeReadApi") -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.classes import PageContext, config_by_slug
    from yap.ui.intervals import Interval

    cfg = config_by_slug(slug)
    as_of = date(2026, 9, 10)
    ctx = PageContext(
        cfg=cfg,
        api=api,
        ccy="CZK",
        today=as_of,
        interval=Interval.ALL,
        positions=state.positions(
            api, as_of=as_of, ccy="CZK", asset_class=cfg.asset_class, kind=cfg.kind
        ),
    )
    assert cfg.add_record_form is not None
    cfg.add_record_form(ctx)


def run(slug: str, api: "FakeReadApi") -> AppTest:
    return AppTest.from_function(
        _app, kwargs={"slug": slug, "api": api}, default_timeout=60
    ).run()


def test_every_config_has_a_form() -> None:
    from yap.ui.classes import CONFIGS

    assert all(cfg.add_record_form is not None for cfg in CONFIGS)


def test_trade_form_submits_a_buy(fake_api: FakeReadApi) -> None:
    at = run("etf", fake_api)
    assert not at.exception

    at.session_state["etf_trade_identifier"] = "VWCE"
    at.session_state["etf_trade_qty"] = 3.0
    at.session_state["etf_trade_price"] = 100.0
    at.button[0].click().run()

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_trade"
    assert payload["asset_class"] == "etf"
    assert payload["identifier"] == "VWCE"
    assert payload["tx_type"] == "BUY"
    assert payload["quantity"] == 3.0
    assert payload["price"] == 100.0
    # gross and unsigned: core.models.normalize_amount applies the sign.
    assert payload["amount"] == 300.0
    assert at.toast[0].value.startswith("Added")
    # ETF claims no kind: a new asset here is created untagged.
    assert payload["asset_extra"] is None


def test_trade_form_tags_a_new_mutual_fund_with_its_kind(
    fake_api: FakeReadApi,
) -> None:
    """Mutual Funds claims kind "mutual"; a hand-added fund must get it too,
    or it would be created and then invisible on this very page."""
    at = run("mutual_funds", fake_api)
    assert not at.exception

    at.session_state["mutual_fund_trade_identifier"] = "XX0000000058"
    at.session_state["mutual_fund_trade_qty"] = 5.0
    at.session_state["mutual_fund_trade_price"] = 40.0
    at.button[0].click().run()

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_trade"
    assert payload["asset_class"] == "fund"
    assert payload["asset_extra"] == {"kind": "mutual"}


def test_a_sell_negates_the_quantity_but_not_the_amount(fake_api: FakeReadApi) -> None:
    at = run("etf", fake_api)

    at.session_state["etf_trade_identifier"] = "VWCE"
    at.session_state["etf_trade_side"] = "SELL"
    at.session_state["etf_trade_qty"] = 2.0
    at.session_state["etf_trade_price"] = 50.0
    at.button[0].click().run()

    assert not at.exception
    payload = fake_api.calls[-1][1]
    assert payload["tx_type"] == "SELL"
    assert payload["quantity"] == -2.0
    assert payload["amount"] == 100.0


def test_a_fee_becomes_its_own_fee_transaction(fake_api: FakeReadApi) -> None:
    """core.read_api.add_trade has no `fee` parameter."""
    at = run("etf", fake_api)

    at.session_state["etf_trade_identifier"] = "VWCE"
    at.session_state["etf_trade_qty"] = 1.0
    at.session_state["etf_trade_price"] = 100.0
    at.session_state["etf_trade_fee"] = 1.5
    at.button[0].click().run()

    assert not at.exception
    kinds = [call[1]["tx_type"] for call in fake_api.calls if call[0] == "add_trade"]
    assert kinds == ["BUY", "FEE"]
    assert fake_api.calls[-1][1]["amount"] == 1.5
    assert fake_api.calls[-1][1]["quantity"] is None


def test_bond_form_creates_asset_and_interest(fake_api: FakeReadApi) -> None:
    at = run("bonds", fake_api)
    assert not at.exception

    at.session_state["bond_name"] = "Bond Brno 2031"
    at.session_state["bond_amount"] = 25_000.0
    at.session_state["bond_rate"] = 6.5
    at.button[0].click().run()

    assert not at.exception
    created = next(call for call in fake_api.calls if call[0] == "add_asset")
    assert created[1]["extra"]["interest_rate"] == 6.5
    assert created[1]["price_source"] == "none"
    assert "asset_id" not in created[1]
    purchase = fake_api.calls[-1]
    assert purchase[0] == "add_trade"
    assert purchase[1]["tx_type"] == "BUY"
    assert purchase[1]["amount"] == 25_000.0


def test_income_form_is_keyed_by_identifier_not_asset_id(fake_api: FakeReadApi) -> None:
    at = run("stocks", fake_api)
    assert not at.exception

    # The stock page renders the trade form first, then the dividend form.
    # Set dividend amount using the key, which is stable regardless of form order.
    at.session_state["stock_dividend_amount"] = 120.0
    at.button[-1].click().run()

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_income"
    assert payload["tx_type"] == "DIVIDEND"
    assert payload["asset_class"] == "stock"
    assert payload["identifier"] == "MSFT"
    assert "asset_id" not in payload and "kind" not in payload


def test_snapshot_form_records_a_value(fake_api: FakeReadApi) -> None:
    at = run("funds", fake_api)
    assert not at.exception

    # Select the value form by its key, not by position.
    at.session_state["fund_value_amount"] = 1_000.0
    at.button[1].click().run()  # second form: "Add value"

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_value_snapshot"
    assert payload["value"] == 1_000.0
    assert payload["asset_class"] == "fund"
    assert payload["identifier"] == "FUND_HOUSE-ALL-STAR"
    assert "asset_id" not in payload
    # Funds claims ("qualified", "pension", "fund_house"); a new asset defaults to
    # "qualified" -- "pension"/"fund_house" are migration-only provenance.
    assert payload["extra"] == {"kind": "qualified"}


def test_snapshot_form_accepts_nothing_left(fake_api: FakeReadApi) -> None:
    at = run("funds", fake_api)
    assert not at.exception

    # Select the value form by its key, not by position.
    at.session_state["fund_value_amount"] = 0.0
    at.button[1].click().run()  # second form: "Add value"

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_value_snapshot"
    assert payload["value"] == 0.0
    assert payload["asset_class"] == "fund"
    assert payload["identifier"] == "FUND_HOUSE-ALL-STAR"
    assert "asset_id" not in payload
    # Funds claims ("qualified", "pension", "fund_house"); a new asset defaults to
    # "qualified" -- "pension"/"fund_house" are migration-only provenance.
    assert payload["extra"] == {"kind": "qualified"}


def test_snapshot_form_tags_a_new_contribution_with_the_default_kind(
    fake_api: FakeReadApi,
) -> None:
    at = run("funds", fake_api)
    assert not at.exception

    at.session_state["fund_contribution_name"] = (
        "Fund House CR All-Star (FUND_HOUSE-ALL-STAR)"
    )
    at.session_state["fund_contribution_amount"] = 500.0
    at.button[0].click().run()  # first form: "Add contribution"

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_trade"
    assert payload["asset_class"] == "fund"
    assert payload["asset_extra"] == {"kind": "qualified"}


def test_p2p_form_records_a_transaction(fake_api: FakeReadApi) -> None:
    at = run("p2p", fake_api)
    assert not at.exception

    at.session_state["p2p_amount"] = -25.0
    at.button[0].click().run()

    assert not at.exception
    name, payload = fake_api.calls[-1]
    assert name == "add_p2p_transaction"
    assert payload["amount"] == -25.0
    assert payload["platform"] == "Lender A"
    # the platform's own label, mapped to a TxType by core.ledger.map_p2p_type.
    assert payload["raw_type"] == "INVESTMENT"
    assert "tx_type" not in payload
