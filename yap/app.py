"""Yet Another Portfolio v2 entry point: run with `poetry run streamlit run yap/app_v2.py`.

Renamed to app.py at cutover. The sidebar is built once here (currency, sync
badge, sync button); every page body is a function in yap.ui.
"""

from __future__ import annotations

from functools import partial

import streamlit as st
from streamlit.navigation.page import StreamlitPage

from yap.ui import api as api_module
from yap.ui import downloads, login, state, sync_status, theme
from yap.ui.api import ReadApi
from yap.ui.classes import CONFIGS
from yap.ui.dashboard import render_dashboard
from yap.ui.import_page import render_import_page
from yap.ui.shell import render_asset_page


def build_pages(api: ReadApi) -> dict[str, StreamlitPage]:
    """slug -> StreamlitPage, in navigation order (dashboard first)."""
    pages: dict[str, StreamlitPage] = {
        "dashboard": st.Page(
            partial(render_dashboard, api),
            title="Dashboard",
            icon=":material/dashboard:",
            url_path="dashboard",
            default=True,
        )
    }
    for cfg in CONFIGS:
        pages[cfg.slug] = st.Page(
            partial(render_asset_page, cfg, api),
            title=cfg.label,
            icon=cfg.icon,
            url_path=cfg.slug,
        )
    pages["import"] = st.Page(
        partial(render_import_page, api),
        title="Import",
        icon=":material/upload_file:",
        url_path="import",
    )
    return pages


def render_sidebar(api: ReadApi) -> None:
    with st.sidebar:
        currencies = api_module.display_currencies()
        if st.session_state.get(state.CCY_KEY) not in currencies:
            st.session_state[state.CCY_KEY] = currencies[0]
        st.selectbox("Display currency", list(currencies), key=state.CCY_KEY)
        sync_status.badge(api)
        sync_status.sync_button(api)
        sync_status.poll_sync(api)
        st.divider()
        downloads.render(api)
        login.logout_button()


def main() -> None:
    st.set_page_config(
        page_title="Yet Another Portfolio",
        page_icon=":material/finance_mode:",
        layout="wide",
    )
    theme.install()
    # Before the database is opened: nothing runs for a visitor who is not in.
    login.require()

    api = api_module.default_api()
    pages = build_pages(api)
    # The dashboard is registered too: import_page links back to it.
    st.session_state[state.PAGES_KEY] = dict(pages)

    navigation = st.navigation(
        {
            "Portfolio": [pages["dashboard"], *[pages[cfg.slug] for cfg in CONFIGS]],
            "Tools": [pages["import"]],
        }
    )
    render_sidebar(api)
    navigation.run()


main()
