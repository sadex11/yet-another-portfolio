"""The MCP endpoint over streamable HTTP, behind a bearer token."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import streamlit as st
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from yap.core import mcp_token
from yap.mcp_server import tools

logger = logging.getLogger(__name__)

PATH = "/mcp"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def security_settings(extra_hosts: tuple[str, ...]) -> TransportSecuritySettings:
    """Accept this machine's own names plus ``server.allowedHosts``.

    Checking ``Host`` and ``Origin`` stops a web page from reaching the server
    by pointing its own domain name at it (DNS rebinding).
    """
    hosts = [
        entry for name in (*LOCAL_HOSTS, *extra_hosts) for entry in (name, f"{name}:*")
    ]
    return TransportSecuritySettings(
        allowed_hosts=hosts,
        allowed_origins=[
            f"{scheme}://{host}" for scheme in ("http", "https") for host in hosts
        ],
    )


class BearerToken:
    """Let through only requests carrying the current token.

    The token file is read on every request, so creating, replacing and removing
    a token take effect without a restart.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            refusal = self._refusal(scope)
        except mcp_token.TokenError as exc:
            logger.error("MCP: %s", exc)
            refusal = PlainTextResponse("Unauthorized", status_code=401)
        await (refusal or self.app)(scope, receive, send)

    @staticmethod
    def _refusal(scope: Scope) -> PlainTextResponse | None:
        if mcp_token.stored_digest() is None:
            return PlainTextResponse("Not Found", status_code=404)
        header = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and mcp_token.verify(token.strip()):
            return None
        return PlainTextResponse(
            "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
        )


class Endpoint:
    """The route to mount and the lifespan that must run around it.

    Streamlit checks ``server.allowedHosts`` only on its own endpoints, so the
    same names are applied here. The SDK app is built when the server starts,
    once every configuration source has been read.
    """

    def __init__(self) -> None:
        self._app: ASGIApp | None = None
        self.route = Route(PATH, BearerToken(self._serve))

    @asynccontextmanager
    async def lifespan(self, _host: object = None) -> AsyncIterator[None]:
        hosts = tuple(st.get_option("server.allowedHosts") or ())
        app = tools.build().streamable_http_app(
            streamable_http_path=PATH,
            stateless_http=True,
            json_response=True,
            transport_security=security_settings(hosts),
        )
        # A mounted app's own lifespan never runs, so the host has to run it.
        async with app.router.lifespan_context(app):
            self._app = app
            try:
                yield
            finally:
                self._app = None

    async def _serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._app is None:
            await PlainTextResponse("Starting", status_code=503)(scope, receive, send)
            return
        await self._app(scope, receive, send)
