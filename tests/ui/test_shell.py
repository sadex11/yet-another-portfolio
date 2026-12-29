from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from yap.ui.classes import CONFIGS, AssetClassConfig
from yap.ui.shell import TAB_LABELS, headline_values
from tests.ui.fakes import AS_OF, FakeReadApi

SLUGS = [cfg.slug for cfg in CONFIGS]


def _app(slug, api) -> None:
    from datetime import date

    from yap.ui.classes import config_by_slug
    from yap.ui.shell import render_asset_page

    render_asset_page(config_by_slug(slug), api, today=date(2026, 9, 10))


def run(slug: str, api: FakeReadApi) -> AppTest:
    return AppTest.from_function(
        _app, kwargs={"slug": slug, "api": api}, default_timeout=60
    ).run()


@pytest.mark.parametrize("slug", SLUGS)
def test_page_renders_with_data(slug: str, fake_api: FakeReadApi) -> None:
    at = run(slug, fake_api)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == list(TAB_LABELS)
    assert len(at.metric) >= 7
    labels = [m.label for m in at.metric]
    assert labels[:3] == ["Value", "Invested", "P/L"]
    assert {"Return %", "Ann. (XIRR)", "Ann. (TWR)"} <= set(labels)
    # value_pl + growth + xirr_trend + drawdown + monthly_return
    charts = at.get("plotly_chart")
    assert len(charts) >= 5
    chart_keys = {
        c.key
        for c in charts
        if c.key is not None
        and c.key.endswith(("_growth", "_xirr_trend", "_drawdown", "_monthly_return"))
    }
    assert len(chart_keys) >= 4
    assert len(at.button_group) == 1  # the interval control


@pytest.mark.parametrize("slug", SLUGS)
def test_page_renders_empty(slug: str, empty_api: FakeReadApi) -> None:
    at = run(slug, empty_api)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["Add / Import"]
    assert [m.value for m in at.metric][:2] == ["CZK 0.00", "CZK 0.00"]
    assert any("No " in info.value for info in at.info)


def test_titles_come_from_the_config(fake_api: FakeReadApi) -> None:
    at = run("p2p", fake_api)
    assert at.title[0].value == "P2P"


def test_interval_switch_reruns_without_error(fake_api: FakeReadApi) -> None:
    from yap.ui.intervals import Interval

    at = run("etf", fake_api)
    at.button_group[0].set_value(Interval.M1).run()

    assert not at.exception
    assert at.session_state["yap_interval"] is Interval.M1


def test_headline_values_respect_headline_pl() -> None:
    api = FakeReadApi()
    by_key = {cfg.key: cfg for cfg in CONFIGS}

    p2p_positions = api.positions(as_of=AS_OF, display_ccy="CZK", asset_class="p2p")
    _, _, pnl, income = headline_values(p2p_positions, by_key["p2p"])
    assert pnl == pytest.approx(income)

    stock_positions = api.positions(as_of=AS_OF, display_ccy="CZK", asset_class="stock")
    _, _, pnl, _ = headline_values(stock_positions, by_key["stock"])
    expected = float(
        (
            stock_positions["value"]
            - stock_positions["net_invested"]
            + stock_positions["income"]
        ).sum()
    )
    assert pnl == pytest.approx(expected)

    assert headline_values(pd.DataFrame(), by_key["etf"]) == (0.0, 0.0, 0.0, 0.0)


def test_missing_fx_is_shown_not_crashes(fake_api: FakeReadApi) -> None:
    from yap.core.metrics.fx_matrix import MissingFx

    fake_api.raise_missing_fx = MissingFx(
        [("PLN", "2026-09-10"), ("SEK", "2026-09-01")]
    )
    at = run("etf", fake_api)

    assert not at.exception
    assert any("exchange rate" in el.value.lower() for el in at.error)
    assert any("PLN" in el.value for el in at.error)


def test_classes_with_a_platform_get_an_uploader(fake_api: FakeReadApi) -> None:
    at = run("p2p", fake_api)

    assert not at.exception
    assert len(at.get("file_uploader")) == 1
    assert at.selectbox[-1].options == [
        "Auto",
        "Broker X",
        "Lender A",
        "Lender B",
        "Fund Shop",
    ]
    assert at.selectbox[-1].value == "Lender A"


def test_funds_page_growth_chart_shows_both_labeled_lines(
    fake_api: FakeReadApi,
) -> None:
    """The Funds page mixes a normally-priced ("qualified") and a
    snapshot-priced ("pension") fund, so its growth chart must show both the
    priced line and a separately labeled snapshot line."""
    from yap.ui import state
    from yap.ui.classes import config_by_slug
    from yap.ui.components import charts

    cfg = config_by_slug("funds")
    growth = state.growth_series(
        fake_api, ccy="CZK", to=AS_OF, asset_class=cfg.asset_class, kind=cfg.kind
    )
    growth = state.label_growth_keys(growth, label=cfg.label)
    fig = charts.growth_chart(growth, title="Funds growth of 100")

    names = {trace.name for trace in fig.data}
    assert cfg.label in names
    assert f"{cfg.label} (snapshot)" in names


def test_funds_page_shows_a_snapshot_split_caption(fake_api: FakeReadApi) -> None:
    at = run("funds", fake_api)

    assert not at.exception
    assert any("snapshot" in c.value.lower() for c in at.caption)


def _app_with_cfg(cfg, api) -> None:
    from datetime import date

    from yap.ui.shell import render_asset_page

    render_asset_page(cfg, api, today=date(2026, 9, 10))


def test_a_wholly_snapshot_kind_page_shows_a_distinct_caption(
    fake_api: FakeReadApi,
) -> None:
    """I-3 fix: a kind-filtered page whose ENTIRE kind is snapshot-valued has
    nothing to split against -- ``state.value_series`` never produces a
    ``":snapshot"`` key for it (see its own ``is_snapshot.all()`` branch) --
    so the pre-existing ``is_split`` caption never fires for it, and the page
    silently showed no explanation at all before this fix. ``"pension"`` is the
    only kind in the fake ledger that is 100% snapshot-valued (unlike the
    real "funds" page's mixed kind set), so a one-off config narrowed to just
    that kind reproduces the case without touching the fake or the real
    ``CONFIGS`` registry."""
    cfg = AssetClassConfig(
        key="pension_only",
        slug="pension_only",
        label="Pension Only",
        icon=":material/savings:",
        asset_class="fund",
        kind=("pension",),
        default_kind="pension",
        has_market_price=False,
        identifier_label="Fund",
        value_label="Fund value",
        income_label=None,
        headline_pl="pl",
        empty_hint="No funds yet.",
    )
    at = AppTest.from_function(
        _app_with_cfg, kwargs={"cfg": cfg, "api": fake_api}, default_timeout=60
    ).run()

    assert not at.exception
    captions = [c.value.lower() for c in at.caption]
    assert any("snapshot" in c for c in captions)
    assert any("aren't available" in c for c in captions)
    # Distinct from the split-case wording: nothing here is "shown
    # separately" -- there is no priced holding sharing the key at all.
    assert not any("shown separately" in c or "reflect only" in c for c in captions)


def test_classes_without_a_platform_have_no_uploader(fake_api: FakeReadApi) -> None:
    at = run("bonds", fake_api)

    assert not at.exception
    assert at.get("file_uploader") == []


def test_split_series_survives_the_real_interval_delta_after_folding() -> None:
    """C-A regression, against the REAL core.read_api.interval_delta (not the
    fake): after a mixed-kind page's split (see state.value_series), a
    series can carry two keys per date ("total"/"total:snapshot"). The real
    interval_delta() requires exactly one key and raises on that -- shell.
    _folded_total() must fold the series back to one row per day, keyed
    "total", before it reaches interval_delta(), and the combined figures
    must be each day's cross-key sum."""
    from datetime import date

    from yap.core import read_api
    from yap.core.metrics.intervals import Interval
    from yap.ui.shell import _folded_total

    series = pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2026-09-09"),
                pd.Timestamp("2026-09-09"),
                pd.Timestamp("2026-09-10"),
                pd.Timestamp("2026-09-10"),
            ],
            "key": ["total", "total:snapshot", "total", "total:snapshot"],
            "value": [100.0, 40.0, 110.0, 40.0],
            "net_invested": [90.0, 40.0, 90.0, 40.0],
            "income_cum": [0.0, 0.0, 0.0, 0.0],
            "pnl": [10.0, 0.0, 20.0, 0.0],
            "is_snapshot": [False, True, False, True],
        }
    )

    with pytest.raises(ValueError, match="one series"):
        read_api.interval_delta(series, interval=Interval.D1, as_of=date(2026, 9, 10))

    folded = _folded_total(series)
    delta = read_api.interval_delta(
        folded, interval=Interval.D1, as_of=date(2026, 9, 10)
    )

    assert delta.start == pytest.approx(140.0)
    assert delta.end == pytest.approx(150.0)
    assert delta.value_change == pytest.approx(10.0)
    assert delta.invested_change == pytest.approx(0.0)
    assert delta.pnl_change == pytest.approx(10.0)


def test_monthly_return_bar_uses_the_folded_combined_series() -> None:
    """C-B regression: shell.render_overview_tab must fold a split series to
    one key before monthly_returns() sees it -- monthly_returns() is not
    key-aware, so on an unfolded two-key frame sorted by date, a month's
    start/end row can land on either key's row, producing phantom flows and
    a wrong return. Folding first (via ``_folded_total``, the same helper
    interval_delta uses) gives the correct combined figure."""
    from yap.core.metrics.returns import monthly_returns
    from yap.ui.shell import _folded_total

    series = pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2026-01-01"),
                pd.Timestamp("2026-01-01"),
                pd.Timestamp("2026-01-31"),
                pd.Timestamp("2026-01-31"),
            ],
            "key": ["total", "total:snapshot", "total", "total:snapshot"],
            "value": [1000.0, 500.0, 1010.0, 510.0],
            "net_invested": [1000.0, 500.0, 1000.0, 500.0],
            "income_cum": [0.0, 0.0, 0.0, 0.0],
            "pnl": [0.0, 0.0, 10.0, 10.0],
        }
    )

    folded = _folded_total(series)
    correct = monthly_returns(folded)
    assert len(correct) == 1
    # Combined: 1500 -> 1520, no net flow over the month -> +20/1500.
    assert correct["return_pct"].iloc[0] == pytest.approx(20.0 / 1500.0)

    # The bug this test guards against: without folding first, monthly_
    # returns() pairs a month's own group.iloc[0]/iloc[-1] rows regardless of
    # key, producing a different (wrong) number for the same month.
    unfolded = monthly_returns(series)
    assert unfolded["return_pct"].iloc[0] != pytest.approx(
        correct["return_pct"].iloc[0]
    )


def test_holdings_and_charts_run_to_what_was_booked_after_the_newest_close(
    fake_api: FakeReadApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A buy recorded after the last price fetch shows in cards and chart alike."""
    asked: dict[str, object] = {}

    def record(name: str, argument: str) -> None:
        real = getattr(fake_api, name)

        def spy(*args: object, **kwargs: object) -> object:
            asked[name] = kwargs[argument]
            return real(*args, **kwargs)

        monkeypatch.setattr(fake_api, name, spy)

    record("positions", "as_of")
    record("value_series", "to")
    record("interval_delta", "as_of")
    monkeypatch.setattr(fake_api, "newest_close", lambda: date(2026, 9, 7))
    booked = pd.DataFrame({"date": ["2026-09-09", "2026-12-01"]})
    real = fake_api.transactions

    def transactions(**kwargs: object) -> pd.DataFrame:
        frame = real(**kwargs)
        frame.loc[frame.index[: len(booked)], "date"] = list(booked["date"])
        return frame

    monkeypatch.setattr(fake_api, "transactions", transactions)

    at = run("etf", fake_api)

    assert not at.exception
    # The one dated after today does not count.
    assert asked == {
        # Today, so the rates are the Portfolio page's.
        "positions": date(2026, 9, 10),
        "value_series": date(2026, 9, 9),
        "interval_delta": date(2026, 9, 7),
    }
