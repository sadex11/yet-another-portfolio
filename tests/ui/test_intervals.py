from __future__ import annotations

from streamlit.testing.v1 import AppTest

from yap.ui.intervals import INTERVAL_KEY, INTERVAL_ORDER, Interval


def test_interval_order_is_the_spec_order() -> None:
    assert [item.value for item in INTERVAL_ORDER] == [
        "1D",
        "1W",
        "1M",
        "YTD",
        "1Y",
        "ALL",
    ]


def _app() -> None:
    import streamlit as st

    from yap.ui.intervals import interval_control

    selected = interval_control()
    st.write(selected.value)


def test_control_defaults_to_all_and_writes_the_global_key() -> None:
    at = AppTest.from_function(_app, default_timeout=30).run()

    assert not at.exception
    assert at.button_group[0].value is Interval.ALL
    assert at.markdown[0].value == "ALL"
    assert at.session_state[INTERVAL_KEY] is Interval.ALL


def test_selection_survives_a_rerun() -> None:
    at = AppTest.from_function(_app, default_timeout=30).run()
    at.button_group[0].set_value(Interval.M1).run()  # type: ignore[arg-type]

    assert not at.exception
    assert at.session_state[INTERVAL_KEY] is Interval.M1
    assert at.markdown[0].value == "1M"
