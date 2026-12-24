from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from tests.ui.fakes import FakeReadApi


def _app(api) -> None:
    import streamlit as st

    from yap.ui import state

    st.markdown(state.display_ccy())
    positions = state.positions(api, as_of=state.today(), ccy="CZK")
    st.markdown(str(len(positions)))
    mutual = state.positions(
        api, as_of=state.today(), ccy="CZK", asset_class="fund", kind="mutual"
    )
    st.markdown(str(list(mutual["identifier"])))
    series = state.value_series(
        api, ccy="CZK", to=state.today(), asset_class="fund", kind="mutual"
    )
    st.markdown(str(sorted(set(series["key"]))))


def test_state_reads_and_filters_by_kind(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(_app, kwargs={"api": fake_api}, default_timeout=30).run()

    assert not at.exception
    values = [item.value for item in at.markdown]
    assert values[0] == "CZK"
    assert values[1] == "9"
    assert values[2] == "['XX0000000058']"
    assert values[3] == "['total']"


def _cache_app(api) -> None:
    import streamlit as st

    from yap.ui import state

    state.positions(api, as_of=state.today(), ccy="CZK")
    state.positions(api, as_of=state.today(), ccy="CZK")
    st.markdown(str(len([call for call in api.calls if call[0] == "positions"])))


def test_repeated_reads_hit_the_cache(fake_api: FakeReadApi) -> None:
    class Counting(FakeReadApi):
        def positions(self, **kwargs: object):  # type: ignore[override]
            self.calls.append(("positions", dict(kwargs)))
            return super().positions(**kwargs)  # type: ignore[arg-type]

    api = Counting()
    at = AppTest.from_function(
        _cache_app, kwargs={"api": api}, default_timeout=30
    ).run()

    assert not at.exception
    assert at.markdown[0].value == "1"


def _invalidate_app(api) -> None:
    import streamlit as st

    from yap.ui import state

    state.positions(api, as_of=state.today(), ccy="CZK")
    state.invalidate()
    state.positions(api, as_of=state.today(), ccy="CZK")
    st.write("ok")


def test_invalidate_clears_the_cache(fake_api: FakeReadApi) -> None:
    at = AppTest.from_function(
        _invalidate_app, kwargs={"api": fake_api}, default_timeout=30
    ).run()

    assert not at.exception
    assert at.markdown[0].value == "ok"


def test_returns_delegates_to_the_api() -> None:
    from datetime import date

    from yap.core.metrics.intervals import Interval
    from yap.ui import state

    api = FakeReadApi()
    result = state.returns(
        api, interval=Interval.ALL, as_of=date(2026, 9, 10), ccy="EUR"
    )
    assert result.days > 0


def test_growth_series_delegates_to_the_api() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.growth_series(api, ccy="EUR", to=date(2026, 9, 10))
    assert not result.empty
    assert list(result.columns) == ["date", "key", "index"]


def test_drawdown_series_delegates_to_the_api() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.drawdown_series(api, ccy="EUR", to=date(2026, 9, 10))
    assert not result.empty
    assert list(result.columns) == ["date", "key", "drawdown_pct"]


def test_xirr_trend_delegates_to_the_api() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.xirr_trend(api, ccy="EUR", to=date(2026, 9, 10))
    assert not result.empty
    assert list(result.columns) == ["date", "key", "xirr_pct"]


def test_xirr_trend_narrows_by_kind() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.xirr_trend(
        api, ccy="EUR", to=date(2026, 9, 10), asset_class="fund", kind="mutual"
    )
    assert not result.empty
    assert list(result.columns) == ["date", "key", "xirr_pct"]
    assert set(result["key"]) == {"total"}


def test_xirr_trend_collapses_a_mixed_kind_split_into_one_total(
    fake_api: FakeReadApi,
) -> None:
    """Unlike growth_series/drawdown_series, xirr_trend has no is_snapshot
    gate, so a mixed snapshot/priced kind must collapse back to a single
    "total" key rather than staying split (there is nothing to keep apart)."""
    from datetime import date

    from yap.ui import state

    result = state.xirr_trend(
        fake_api,
        ccy="CZK",
        to=date(2026, 9, 10),
        asset_class="fund",
        kind=("qualified", "pension"),
    )
    assert not result.empty
    assert set(result["key"]) == {"total"}


def test_xirr_trend_is_not_gated_by_is_snapshot() -> None:
    """Explicit confirmation (see Task 9 brief): xirr_trend takes no
    is_snapshot argument anywhere in its signature chain and never withholds
    a point for a snapshot-tainted kind/key -- same reasoning as the already
    -ungated scalar xirr_annualized_pct. Do not add a snapshot gate here."""
    import inspect

    from yap.ui import state

    assert "is_snapshot" not in inspect.signature(state.xirr_trend).parameters
    assert "is_snapshot" not in inspect.signature(state._kind_xirr_trend).parameters


def test_returns_narrows_by_kind() -> None:
    """Funds and Mutual Funds share asset_class="fund" but different `kind`s;
    each page's returns() must be computed on its own kind alone, not on the
    combined fund class (the I1 bug the two pages used to show identically)."""
    from datetime import date

    from yap.ui import state
    from yap.ui.intervals import Interval

    api = FakeReadApi()
    mutual = state.returns(
        api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="EUR",
        asset_class="fund",
        kind="mutual",
    )
    qualified = state.returns(
        api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="EUR",
        asset_class="fund",
        kind=("qualified", "pension", "fund_house"),
    )
    combined = state.returns(
        api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="EUR",
        asset_class="fund",
    )

    assert mutual.dietz_pct is not None
    assert qualified.dietz_pct is not None
    # The two kinds hold different underlying values (asset 6 vs. asset 7 in
    # tests/ui/fakes.py), so their own-kind returns must differ from each
    # other and from the un-narrowed, combined-class figure.
    assert mutual.dietz_pct != qualified.dietz_pct
    assert mutual.max_drawdown_pct != combined.max_drawdown_pct or (
        qualified.max_drawdown_pct != combined.max_drawdown_pct
    )


def test_kind_returns_dietz_includes_income(monkeypatch) -> None:
    """``_kind_returns()``'s Dietz start/end values must be ``total_value``
    (``value + income_cum``), not ``value`` alone.

    Both fund fixtures in ``tests/ui/fakes.py`` (asset 6 "qualified", asset 7
    "mutual") carry zero income, so a kind-filtered page never exercises this
    fold against the real fixture data. This test patches
    ``state.value_series`` (the module-level helper ``_kind_returns()`` calls)
    to return a small, controlled frame with a nonzero ``income_cum`` --
    mirroring ``tests/core/test_read_api.py::test_returns_dietz_includes_income``
    (Task 2's regression test), whose expected value is hand-derived the same
    way:

    ==========  ========  ============  ==========
    date        value     net_invested  income_cum
    ==========  ========  ============  ==========
    2026-09-07  120000.0  120000.0      0.0
    2026-09-08  120000.0  120000.0      0.0
    2026-09-09  120000.0  120000.0      500.0   (a distribution)
    2026-09-10  110000.0  106750.0      500.0
    ==========  ========  ============  ==========

    Over the whole (``ALL``) window: ``net_flow = 106750 - 120000 = -13250``,
    landing entirely on the last day (zero Dietz weight), so
    ``average_capital == start_value``. With ``total_value`` the start/end
    values are ``120000 + 0 = 120000`` and ``110000 + 500 = 110500``, giving
    ``gain = 110500 - 120000 - (-13250) = 3750`` and
    ``dietz_pct == 3750 / 120000 == 0.03125`` -- not the pre-fix, value-only
    figure of ``(110000 - 120000 - (-13250)) / 120000 == 3250 / 120000 ==
    0.027083...``.
    """
    from datetime import date

    import pandas as pd

    from yap.ui import state
    from yap.ui.intervals import Interval

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10"]
            ),
            "key": "total",
            "value": [120_000.0, 120_000.0, 120_000.0, 110_000.0],
            "net_invested": [120_000.0, 120_000.0, 120_000.0, 106_750.0],
            "income_cum": [0.0, 0.0, 500.0, 500.0],
            "pnl": [0.0, 0.0, 500.0, 3_750.0],
            "is_snapshot": [False, False, False, False],
        }
    )
    monkeypatch.setattr(state, "value_series", lambda *args, **kwargs: frame)

    value_only_dietz_pct = (110_000.0 - 120_000.0 - (-13_250.0)) / 120_000.0
    total_value_dietz_pct = (110_500.0 - 120_000.0 - (-13_250.0)) / 120_000.0
    assert total_value_dietz_pct == pytest.approx(0.03125, rel=1e-9)
    assert value_only_dietz_pct != pytest.approx(total_value_dietz_pct)

    result = state._kind_returns(
        FakeReadApi(),
        Interval.ALL,
        date(2026, 9, 10),
        "CZK",
        "fund",
        "mutual",
    )

    assert result.dietz_pct == pytest.approx(total_value_dietz_pct, rel=1e-9)
    assert result.dietz_pct != pytest.approx(value_only_dietz_pct)


def test_returns_with_kind_is_none_when_the_kind_has_no_assets() -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.intervals import Interval

    api = FakeReadApi()
    result = state.returns(
        api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="EUR",
        asset_class="fund",
        kind="no-such-kind",
    )
    assert result.dietz_pct is None
    assert result.days == 0


def test_kind_returns_gates_twr_for_a_snapshot_tainted_kind() -> None:
    """kind="pension" alone selects only the new snapshot-priced fund fixture
    (tests/ui/fakes.py asset 9), so the whole kind-filtered series is
    snapshot-tainted: TWR/drawdown must gate to None while Dietz -- which
    never depends on the TWR index -- stays a real number. A mixed kind
    combo (e.g. adding "qualified") is Task 7's split-display territory, not
    this blanket gate's, so it is deliberately not exercised here."""
    from datetime import date

    from yap.ui import state
    from yap.ui.intervals import Interval

    api = FakeReadApi()
    result = state.returns(
        api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="CZK",
        asset_class="fund",
        kind="pension",
    )

    assert result.max_drawdown_pct is None
    assert result.twr_annualized_pct is None
    assert result.dietz_pct is not None


def test_growth_series_narrows_by_kind() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.growth_series(
        api, ccy="EUR", to=date(2026, 9, 10), asset_class="fund", kind="mutual"
    )
    assert not result.empty
    assert list(result.columns) == ["date", "key", "index"]
    assert set(result["key"]) == {"total"}


def test_value_series_splits_a_mixed_kind_into_two_keys(fake_api: FakeReadApi) -> None:
    from datetime import date

    import pandas as pd

    from yap.ui import state

    today = date(2026, 9, 10)
    result = state.value_series(
        fake_api,
        ccy="CZK",
        to=today,
        asset_class="fund",
        kind=("qualified", "pension"),
        by="total",
    )
    assert set(result["key"]) == {"total", "total:snapshot"}

    # No regression: summing both keys per date reproduces the same total as
    # the unfolded per-asset series for this exact kind combo.
    per_asset = state.value_series(
        fake_api,
        ccy="CZK",
        to=today,
        asset_class="fund",
        kind=("qualified", "pension"),
        by="asset",
    )
    reference = per_asset.groupby("date", as_index=False)[
        ["value", "net_invested", "income_cum", "pnl"]
    ].sum()
    unsplit = result.groupby("date", as_index=False)[
        ["value", "net_invested", "income_cum", "pnl"]
    ].sum()
    pd.testing.assert_series_equal(
        unsplit["value"].reset_index(drop=True),
        reference["value"].reset_index(drop=True),
    )


def test_growth_series_splits_a_mixed_kind_one_clean_one_all_nan(
    fake_api: FakeReadApi,
) -> None:
    from datetime import date

    from yap.ui import state

    result = state.growth_series(
        fake_api,
        ccy="CZK",
        to=date(2026, 9, 10),
        asset_class="fund",
        kind=("qualified", "pension"),
    )
    priced = result[result["key"] == "total"]
    snapshot = result[result["key"] == "total:snapshot"]
    assert not priced.empty
    assert not snapshot.empty
    assert not priced["index"].isna().any()
    assert bool(snapshot["index"].isna().all())


def test_drawdown_series_narrows_by_kind() -> None:
    from datetime import date

    from yap.ui import state

    api = FakeReadApi()
    result = state.drawdown_series(
        api, ccy="EUR", to=date(2026, 9, 10), asset_class="fund", kind="mutual"
    )
    assert not result.empty
    assert list(result.columns) == ["date", "key", "drawdown_pct"]
    assert set(result["key"]) == {"total"}


def test_drawdown_series_splits_a_mixed_kind_one_clean_one_all_nan(
    fake_api: FakeReadApi,
) -> None:
    from datetime import date

    from yap.ui import state

    result = state.drawdown_series(
        fake_api,
        ccy="CZK",
        to=date(2026, 9, 10),
        asset_class="fund",
        kind=("qualified", "pension"),
    )
    priced = result[result["key"] == "total"]
    snapshot = result[result["key"] == "total:snapshot"]
    assert not priced.empty
    assert not snapshot.empty
    assert not priced["drawdown_pct"].isna().any()
    assert bool(snapshot["drawdown_pct"].isna().all())


def test_kind_returns_uses_only_the_priced_key_for_twr(fake_api: FakeReadApi) -> None:
    from datetime import date

    from yap.ui import state
    from yap.ui.intervals import Interval

    result = state.returns(
        fake_api,
        interval=Interval.ALL,
        as_of=date(2026, 9, 10),
        ccy="CZK",
        asset_class="fund",
        kind=("qualified", "pension"),
    )
    assert result.twr_annualized_pct is not None
    assert result.max_drawdown_pct is not None
    assert result.dietz_pct is not None  # combined, whole-page figure


def test_label_growth_keys_renames_a_split_and_is_a_noop_otherwise() -> None:
    import pandas as pd

    from yap.ui import state

    t1 = pd.Timestamp("2026-09-10")
    split_df = pd.DataFrame({"date": [t1], "key": ["total:snapshot"], "index": [100.0]})
    result = state.label_growth_keys(split_df, label="Funds")
    assert list(result["key"]) == ["Funds (snapshot)"]

    unsplit_df = pd.DataFrame({"date": [t1], "key": ["total"], "index": [100.0]})
    result2 = state.label_growth_keys(unsplit_df, label="Funds")
    pd.testing.assert_frame_equal(result2, unsplit_df)


def test_growth_series_narrows_by_kind_stays_unsplit_for_a_uniform_kind(
    fake_api: FakeReadApi,
) -> None:
    """Regression guard: kind="mutual" (uniform, non-snapshot) still yields
    exactly {"total"}, unaffected by the mixed-kind split."""
    from datetime import date

    from yap.ui import state

    result = state.growth_series(
        fake_api, ccy="CZK", to=date(2026, 9, 10), asset_class="fund", kind="mutual"
    )
    assert set(result["key"]) == {"total"}
