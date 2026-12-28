"""Yet Another Portfolio entry point: `poetry run python -m streamlit run yap/app.py`.

The pages are in :mod:`yap.main`. This wraps them in :class:`st.App` so that
requests which never reach the script, such as uploads, can be checked too, and
so that the MCP endpoint (:mod:`yap.mcp_server`) is served beside them.
"""

from __future__ import annotations

import streamlit as st
from starlette.middleware import Middleware

from yap.mcp_server.http import Endpoint
from yap.ui.guard import RequestGuard

mcp = Endpoint()
app = st.App(
    "main.py",
    routes=[mcp.route],
    lifespan=mcp.lifespan,
    middleware=[Middleware(RequestGuard)],
)
