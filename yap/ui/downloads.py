"""Sidebar "Statements": one download button per broker, last download time,
and the confirm-import step.

A button spawns ``python -m yap.core.cli download <source>`` through
core's ``trigger_download`` -- a headless Claude Code run that fetches the
statement in the user's logged-in browser and dry-runs the import. Nothing
reaches the ledger until the user clicks **Import** on the preview, which backs
up the database first.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from yap.core import connectors
from yap.ui import format as fmt, state
from yap.ui.api import ReadApi

PROCS_KEY = "yap_download_procs"


def _sources() -> list[tuple[str, str]]:
    """(source, label) for every download connector, in sidebar order."""
    return [(name, item.label) for name, item in connectors.downloads().items()]


def _browser() -> str:
    from yap.core.downloads.saving import browser

    return browser().name


def _trigger(source: str) -> Any:
    """Spawn the download CLI in the background. Patched in tests."""
    from yap.core.sync.trigger import trigger_download

    return trigger_download(source)


def _unsupported() -> str | None:
    """Why this server cannot download (no Mac browser), or None. Patched in tests."""
    from yap.core.downloads.saving import unsupported_reason

    return unsupported_reason()


def local_time(utc_text: str | None) -> str | None:
    """``YYYY-MM-DD HH:MM:SS`` in UTC (as SQLite writes it) -> local ``DD.MM.YYYY HH:MM``."""
    if not utc_text:
        return None
    try:
        moment = datetime.fromisoformat(str(utc_text)).replace(tzinfo=timezone.utc)
    except ValueError:
        return str(utc_text)
    return moment.astimezone().strftime("%d.%m.%Y %H:%M")


def caption(status: Mapping[str, Any], *, running: bool) -> str:
    """The line under a source's button."""
    source = str(status.get("source", ""))
    if running:
        download = connectors.download_settings(source)
        if download.login == "each_time":
            site = download.site
            return f"Downloading… log in to {site} in {_browser()} when it asks"
        return "Downloading…"
    stamp = local_time(status.get("last_downloaded_at"))
    text = f"Last download: {stamp}" if stamp else "Last download: never"
    latest = status.get("latest") or {}
    if latest.get("status") == "login_required":
        site = connectors.download_settings(source).site
        text += f" · Log in to {site} in {_browser()}, then retry"
    elif latest.get("status") == "failed":
        error = str(latest.get("error") or "unknown error")
        hint = re.search(r"Grant Accessibility to [^,]+, then retry", error)
        if hint:
            text += f" · {hint.group(0)}"
        elif re.search(r"extension (is )?not connected", error, re.IGNORECASE):
            text += (
                " · Claude extension not connected: click its icon in the browser "
                "(signed in to claude.ai), then retry"
            )
        else:
            text += f" · Last try failed: {error}"
    return text


def _czk(amount: Any) -> str:
    """``173193.77`` -> ``173 193,77``, as the Czech sites write it."""
    return f"{float(amount):,.2f}".replace(",", " ").replace(".", ",")


def _preview_label(label: str, preview: Mapping[str, Any]) -> str:
    return (
        f"{label}: {preview.get('new', 0)} new of {preview.get('parsed', 0)} "
        "— review and import"
    )


def _source_block(
    api: ReadApi,
    source: str,
    label: str,
    status: Mapping[str, Any],
    *,
    running: bool,
    busy: bool,
    procs: dict[str, Any],
    unsupported: str | None = None,
) -> None:
    """Render one source. ``busy``: some download (maybe another) is running."""
    if st.button(
        label,
        key=f"download_{source}",
        icon=":material/download:",
        # One download at a time: they share the browser and ~/Downloads.
        disabled=busy or unsupported is not None,
        width="stretch",
        help=unsupported or f"Download the last month of {label} transactions",
    ):
        procs[source] = _trigger(source)
        # Rerun so this button is drawn disabled at once, not on the next poll.
        st.rerun()
    st.caption(fmt.plain(caption(status, running=running)))

    latest = status.get("latest") or {}
    if running or latest.get("status") != "downloaded":
        return
    preview = latest.get("preview") or {}
    with st.expander(_preview_label(label, preview)):
        files = [str(entry.get("path", "")) for entry in preview.get("files") or []]
        names = ", ".join(
            Path(path).name for path in files or [latest.get("file_path") or ""]
        )
        dates = f"{latest.get('date_from')} – {latest.get('date_to')}"
        st.caption(f"{fmt.plain(names)} · {dates}")
        st.write(
            f"{preview.get('parsed', 0)} parsed, {preview.get('new', 0)} new, "
            f"{preview.get('duplicates', 0)} already imported"
        )
        if preview.get("value") is not None:
            st.write(
                f"Value {_czk(preview['value'])} CZK"
                f" ({preview.get('gain_pct')} %) on {preview.get('value_date')}"
            )
        for item in preview.get("contributions_new") or []:
            st.caption(f"• contribution {item['month']}: {_czk(item['amount'])} CZK")
        for error in preview.get("errors") or []:
            st.caption(f"• {fmt.plain(error)}")
        if st.button(
            "Import", key=f"confirm_{source}", type="primary", width="stretch"
        ):
            report = api.confirm_download(int(latest["id"]))
            state.invalidate()
            st.toast(
                f"{label}: {report.inserted} imported, {report.skipped} duplicates, "
                f"{len(report.errors)} rejected"
            )
            st.rerun()


def render(api: ReadApi) -> None:
    """The sidebar section. Call inside ``st.sidebar``."""
    st.markdown("**Statements**")
    procs: dict[str, Any] = st.session_state.setdefault(PROCS_KEY, {})
    unsupported = _unsupported()
    if unsupported:
        st.caption(unsupported)
    sources = _sources()
    statuses = {source: api.download_status(source) for source, _ in sources}
    running = [
        source
        for source, _ in sources
        if statuses[source].get("running") or source in procs
    ]
    for source, label in sources:
        _source_block(
            api,
            source,
            label,
            statuses[source],
            running=source in running,
            busy=bool(running),
            procs=procs,
            # A scripted download brings its own browser.
            unsupported=(
                unsupported
                if connectors.download_settings(source).driver == "ai"
                else None
            ),
        )
    poll_downloads(api, tuple(running))


@st.fragment(run_every="5s")
def poll_downloads(api: ReadApi, running: Sequence[str]) -> None:
    """While downloads run, poll them; when one ends, rerun the whole app."""
    if not running:
        return
    procs: dict[str, Any] = st.session_state.setdefault(PROCS_KEY, {})
    done = False
    for source in running:
        process = procs.get(source)
        if process is not None:
            if process.poll() is not None:
                procs.pop(source, None)
                done = True
        elif not api.download_status(source).get("running"):
            # Started by an earlier session: only the database knows it ended.
            done = True
    if done:
        st.rerun(scope="app")
