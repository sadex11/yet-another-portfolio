"""The login form in front of every page. See :mod:`yap.core.auth`.

A login lasts as long as the browser tab's Streamlit session: a reload asks
again. Changing or removing the stored secret ends it at the next interaction.
"""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from yap.core import auth
from yap.ui import guard

#: Holds the hash the session logged in against, not a plain flag.
SESSION_KEY = "yap_login"


def require() -> None:
    """Return when the visitor may see the app; otherwise stop the script."""
    try:
        current = auth.check_usable()
    except auth.AuthError as exc:
        st.error(f"Login is unavailable: {exc}")
        st.stop()
    if current is None:
        return
    if st.session_state.get(SESSION_KEY) == current:
        guard.allow(_session_id(), current)
        return

    with st.form("login", clear_on_submit=True):
        secret = st.text_input("Password or token", type="password")
        submitted = st.form_submit_button("Log in")
    if submitted:
        if auth.verify(secret):
            st.session_state[SESSION_KEY] = current
            st.rerun()
        st.error("Wrong password or token.")
    st.stop()


def logout_button() -> None:
    """In the sidebar, only when there is a login to leave."""
    if SESSION_KEY in st.session_state and st.button("Log out"):
        guard.forget(_session_id())
        st.session_state.clear()
        st.rerun()


def _session_id() -> str:
    context = get_script_run_ctx()
    assert context is not None, "only called from a running script"
    return context.session_id
