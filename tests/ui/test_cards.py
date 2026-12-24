from __future__ import annotations

from streamlit.testing.v1 import AppTest

from yap.ui import format as fmt
from yap.ui.components import cards
from tests.ui.fakes import AS_OF, FakeDelta, FakeReadApi, FakeReturns


def test_headline_cards_show_income_when_the_class_has_one() -> None:
    # Delta.pct is a fraction: 50/|100| = 0.5.
    delta = FakeDelta(100.0, 150.0, 50.0, 10.0, 40.0, 0.5)
    built = cards.headline_cards(
        ccy="CZK",
        interval_label="1M",
        value=150.0,
        invested=100.0,
        pnl=40.0,
        income=12.0,
        income_label="Interest",
        delta=delta,
    )

    assert [card.label for card in built][:4] == [
        "Value",
        "Invested",
        "P/L",
        "Interest",
    ]
    assert built[0].value == "CZK 150.00"
    assert built[0].delta == "+50.00 CZK"
    assert built[2].delta == "+40.00 CZK"
    assert built[3].value == "CZK 12.00"
    assert built[0].help == "Change over 1M"


def test_headline_cards_fall_back_to_pl_percent() -> None:
    built = cards.headline_cards(
        ccy="EUR",
        interval_label="ALL",
        value=150.0,
        invested=100.0,
        pnl=50.0,
        income=0.0,
        income_label=None,
        delta=None,
    )

    assert built[3].label == "P/L %"
    assert built[3].value == "+50.00 %"
    assert built[0].delta is None


def test_holding_cards() -> None:
    positions = FakeReadApi().positions(as_of=AS_OF, display_ccy="CZK")
    row = positions.iloc[0]
    built = cards.holding_cards(row, ccy="CZK")

    assert [card.label for card in built][:5] == [
        "Value",
        "Quantity",
        "Price",
        "P/L",
        "P/L %",
    ]
    assert built[1].value == "42"
    assert built[2].value == "EUR 128.40"
    # pnl_pct arrives as a fraction and is rendered as a percentage.
    assert built[4].value == fmt.ratio_pct(row["pnl_pct"])


def test_holding_cards_survive_an_unpriced_row() -> None:
    """core leaves price_native NaN and pnl_pct NaN for unpriced holdings."""
    positions = FakeReadApi().positions(
        as_of=AS_OF, display_ccy="CZK", asset_class="bond"
    )
    built = cards.holding_cards(positions.iloc[0], ccy="CZK")

    assert built[2].value in {"CZK 0.00", "--"}
    assert built[4].value != ""


def _headline(returns: FakeReturns | None) -> list:
    return cards.headline_cards(
        ccy="EUR",
        interval_label="ALL",
        value=1000.0,
        invested=900.0,
        pnl=100.0,
        income=10.0,
        income_label="Income",
        delta=None,
        returns=returns,
    )


def test_headline_cards_keeps_the_five_existing_tiles_and_adds_three() -> None:
    built = _headline(FakeReturns(0.10, 0.12, 0.11, -0.05, 400))
    labels = [card.label for card in built]
    assert labels[:4] == ["Value", "Invested", "P/L", "Income"]
    assert "Return %" in labels
    assert "Ann. (XIRR)" in labels
    assert "Ann. (TWR)" in labels


def test_headline_cards_shows_placeholder_for_none_returns() -> None:
    built = _headline(None)
    by_label = {card.label: card for card in built}
    assert by_label["Return %"].value == "--"
    assert by_label["Ann. (XIRR)"].value == "--"
    assert by_label["Ann. (TWR)"].value == "--"


def test_headline_cards_shows_dash_for_a_guarded_annualized_figure() -> None:
    built = _headline(FakeReturns(0.03, None, None, -0.01, 40))
    by_label = {card.label: card for card in built}
    assert by_label["Return %"].value != "--"
    assert by_label["Ann. (XIRR)"].value == "--"
    assert by_label["Ann. (TWR)"].value == "--"


def test_holding_cards_keeps_the_five_existing_tiles_and_adds_two() -> None:
    positions = FakeReadApi().positions(as_of=AS_OF, display_ccy="CZK")
    row = positions.iloc[0]
    built = cards.holding_cards(row, ccy="CZK", xirr_pct=0.12, yield_on_cost_pct=0.03)

    labels = [card.label for card in built]
    assert labels[:5] == ["Value", "Quantity", "Price", "P/L", "P/L %"]
    assert "Class XIRR" in labels
    assert "Yield on cost" in labels
    by_label = {card.label: card for card in built}
    assert by_label["Class XIRR"].value == fmt.ratio_pct(0.12)
    assert by_label["Yield on cost"].value == fmt.ratio_pct(0.03)


def test_holding_cards_default_xirr_and_yield_to_dash() -> None:
    positions = FakeReadApi().positions(as_of=AS_OF, display_ccy="CZK")
    row = positions.iloc[0]
    built = cards.holding_cards(row, ccy="CZK")

    by_label = {card.label: card for card in built}
    assert by_label["Class XIRR"].value == "--"
    assert by_label["Yield on cost"].value == "--"


def _app() -> None:
    from yap.ui.components import cards

    cards.metric_row(
        [
            cards.Card("Value", "CZK 1.00", "+1.00 CZK"),
            cards.Card("Invested", "CZK 2.00"),
        ]
    )


def test_metric_row_renders_bordered_metrics() -> None:
    at = AppTest.from_function(_app, default_timeout=30).run()

    assert not at.exception
    assert [(m.label, m.value, m.delta) for m in at.metric] == [
        ("Value", "CZK 1.00", "+1.00 CZK"),
        ("Invested", "CZK 2.00", ""),
    ]
