"""The one interval widget. Its key is global so the choice follows the user."""

from __future__ import annotations

import streamlit as st

from yap.core.metrics.intervals import Interval

INTERVAL_KEY = "yap_interval"
INTERVAL_ORDER: tuple[Interval, ...] = (
    Interval.D1,
    Interval.W1,
    Interval.M1,
    Interval.YTD,
    Interval.Y1,
    Interval.ALL,
)

__all__ = [
    "INTERVAL_KEY",
    "INTERVAL_ORDER",
    "Interval",
    "current_interval",
    "interval_control",
]


def current_interval() -> Interval:
    """The interval the user last picked, without rendering anything."""
    value = st.session_state.get(INTERVAL_KEY)
    return value if isinstance(value, Interval) else Interval.ALL


def interval_control(*, label: str = "Interval") -> Interval:
    """Render the segmented control and return the selection.

    The default is seeded through session state rather than the widget's
    ``default=`` argument: the same key is reused on every page, and passing a
    default for a key that already holds a value makes Streamlit warn.
    """
    if INTERVAL_KEY not in st.session_state:
        st.session_state[INTERVAL_KEY] = Interval.ALL

    st.segmented_control(
        label,
        options=list(INTERVAL_ORDER),
        format_func=lambda item: item.value,
        key=INTERVAL_KEY,
        label_visibility="collapsed",
    )
    return current_interval()
