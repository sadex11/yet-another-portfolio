"""Yet Another Portfolio entry point: `poetry run python -m streamlit run yap/app.py`.

The pages are in :mod:`yap.main`. This wraps them in :class:`st.App` so that
requests which never reach the script, such as uploads, can be checked too.
"""

from __future__ import annotations

import streamlit as st
from starlette.middleware import Middleware

from yap.ui.guard import RequestGuard

app = st.App("main.py", middleware=[Middleware(RequestGuard)])
