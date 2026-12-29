"""Last-sync badge, stale warning, and the buttons that spawn the sync CLI.

The UI never syncs in-process: it starts `python -m yap.core.cli sync`
through core's trigger_background() and polls the returned process handle.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

from yap.core.metrics.fx_matrix import MissingFx
from yap.ui import state
from yap.ui.api import ReadApi

RUNNING_KEY = "yap_sync_proc"


def _trigger(jobs: Sequence[str]) -> Any:
    """Spawn the sync CLI in the background. Patched in tests."""
    from yap.core.sync.trigger import trigger_background

    return trigger_background(list(jobs))


def _ago(delta_seconds: float) -> str:
    minutes = int(delta_seconds // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes}m ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h ago"
    return f"{hours // 24}d ago"


def status(runs: pd.DataFrame, *, now: datetime, stale: bool) -> tuple[str, str]:
    """(badge colour, badge text) for the last-sync state."""
    if runs.empty:
        return "gray", "Never synced"

    # `status` is the last run's outcome; `last_success_at` / `last_error` are
    # the only last_*-prefixed columns in sync_runs.LAST_RUN_COLUMNS.
    failed = runs[runs["status"] == "failed"]
    if not failed.empty:
        return "red", "Sync failed: " + ", ".join(str(job) for job in failed["job"])

    stamps = pd.to_datetime(runs["last_success_at"]).dropna()
    if stamps.empty:
        return "gray", "Never synced"

    last = stamps.max().to_pydatetime()
    text = f"Synced {_ago((now - last).total_seconds())}"
    return ("orange", text) if stale else ("green", text)


def missing_fx(error: MissingFx) -> None:
    """Say which rates are missing; the sidebar's sync fetches them."""
    detail = ", ".join(
        f"{currency} (missing from {day})" for currency, day in error.missing
    )
    st.error(
        f"Cannot display data: missing exchange rate for {detail}. "
        "Press Sync now to fetch it, or pick another display currency."
    )


def badge(api: ReadApi, *, now: datetime | None = None) -> None:
    moment = now or datetime.now()
    colour, text = status(
        state.last_sync(api), now=moment, stale=api.is_stale(moment.date())
    )
    st.markdown(f":{colour}-badge[{text}]")


def stale_warning(api: ReadApi, *, today: date) -> None:
    if not api.is_stale(today):
        return
    # Staleness is defined by the backend against the previous business day, not today.
    st.warning(
        "Prices are stale: no close exists for the newest business day or a sync has not succeeded since then."
    )
    if st.button("Refresh prices", key="refresh_prices"):
        st.session_state[RUNNING_KEY] = _trigger(["fx", "prices"])


def outdated_warning(
    api: ReadApi,
    positions: pd.DataFrame,
    *,
    as_of: date,
    asset_class: str | None = None,
) -> None:
    """Name the holdings on this page whose entered value predates a trade."""
    ids = api.outdated_values(as_of=as_of, asset_class=asset_class)
    if not ids or positions.empty:
        return
    shown = positions[positions["asset_id"].isin(ids)]["identifier"]
    if shown.empty:
        return
    # Stored text, so none of it may act as Markdown.
    # Markdown only escapes ASCII punctuation: a backslash before "–" would show.
    punctuation = f"([{re.escape(string.punctuation)}])"
    names = ", ".join(re.sub(punctuation, r"\\\1", str(name)) for name in shown)
    st.warning(
        f"Bought or sold after the value was last entered: {names}. Value and "
        "profit, and the totals with them, are wrong until you enter a new value."
    )


def sync_button(api: ReadApi) -> None:
    running = st.session_state.get(RUNNING_KEY) is not None
    if st.button("Sync now", key="sync_now", disabled=running, width="stretch"):
        st.session_state[RUNNING_KEY] = _trigger(["all"])


@st.fragment(run_every="2s")
def poll_sync(api: ReadApi) -> None:
    """While a sync subprocess is alive, poll it; when it ends, drop the caches."""
    process = st.session_state.get(RUNNING_KEY)
    if process is None:
        return
    if process.poll() is None:
        st.caption("Sync running...")
        return
    st.session_state.pop(RUNNING_KEY, None)
    state.invalidate()
    st.rerun(scope="app")
