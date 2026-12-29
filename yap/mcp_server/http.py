"""The MCP endpoint over streamable HTTP, behind a bearer token."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from ipaddress import ip_address
from urllib.parse import urlsplit

import anyio
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from streamlit import config
from streamlit.web.server.starlette.starlette_websocket import is_host_allowed

from yap.core import mcp_token
from yap.core.config import load_config
from yap.mcp_server import calllog, tools

logger = logging.getLogger(__name__)

#: Longest request body read; a tool call is a few hundred bytes.
MAX_BODY = 1024 * 1024
LOCAL_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
#: Any of these says a request from this machine started somewhere else.
FORWARDING_HEADERS = frozenset(
    {
        b"forwarded",
        b"via",
        b"x-forwarded-for",
        b"x-forwarded-host",
        b"x-forwarded-proto",
        b"x-real-ip",
    }
)


def path() -> str:
    """``/mcp``, under ``server.baseUrlPath`` as the rest of the app is."""
    base = str(config.get_option("server.baseUrlPath") or "").strip("/")
    return f"/{base}/mcp" if base else "/mcp"


def _name(netloc: str) -> str | None:
    if "@" in netloc:
        return None
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


def host_refusal(host: str, origin: str | None) -> PlainTextResponse | None:
    """Refuse a ``Host`` the web app would refuse, or a foreign ``Origin``.

    This stops a web page from reaching the server by pointing its own domain
    name at it (DNS rebinding). Streamlit applies ``server.allowedHosts`` only
    to its own endpoints, so its check is called here. This machine's own names
    are always accepted. A browser request must come from the same host or from
    this machine.
    """
    # An empty list lets the web app answer to any name; here it means none.
    listed = bool(config.get_option("server.allowedHosts"))
    if _name(host) not in LOCAL_NAMES and not (listed and is_host_allowed(host)):
        return PlainTextResponse("Invalid Host header", status_code=421)
    if origin is not None:
        try:
            source = urlsplit(origin)
            same = source.netloc.lower() == host.lower()
            local = source.hostname in LOCAL_NAMES
        except ValueError:
            same = local = False
        if not (same or local):
            return PlainTextResponse("Invalid Origin header", status_code=403)
    return None


def is_private(scope: Scope) -> bool:
    """Whether the token travelled where others cannot read it.

    TLS, or a caller on this machine. A proxy on this machine that says it
    forwards a request is only believed with TLS: uvicorn takes the scheme from
    ``X-Forwarded-Proto`` when it comes over 127.0.0.1. A forwarder that adds no
    header, such as ``ssh -L`` or ``socat``, cannot be told from a local caller.
    """
    client = scope.get("client")
    host = str(client[0]) if client else ""
    if scope.get("scheme") == "https":
        return True
    if any(key.lower() in FORWARDING_HEADERS for key, _ in scope.get("headers", [])):
        return False
    try:
        address = ip_address(host)
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return (mapped or address).is_loopback


class Guard:
    """Let through only requests for this server carrying a valid token.

    The token file is read on every request, so creating, replacing and removing
    a token take effect without a restart.
    """

    def __init__(self, app: ASGIApp, *, allow_plain_http: object = False) -> None:
        self.app = app
        self.allow_plain_http = allow_plain_http
        #: What has been logged already. A line per request would let anyone
        #: who reaches the endpoint fill the log.
        self.setting_reported = False
        self.token_error: str | None = None
        self.refused = calllog.Refusals()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            refusal = self._refusal(scope)
        except mcp_token.TokenError as exc:
            if str(exc) != self.token_error:
                self.token_error = str(exc)
                logger.error("MCP: %s", exc)
            old = isinstance(exc, mcp_token.OldTokenError)
            reason = "token file from an older version" if old else "damaged token file"
            refusal = _unauthorized(), reason
        if refusal is None:
            await self.app(scope, receive, send)
            return
        response, reason = refusal
        client = scope.get("client")
        # A switched off endpoint is not worth a line per probe.
        if response.status_code != 404:
            self.refused(
                str(client[0]) if client else "unknown", response.status_code, reason
            )
        await response(scope, receive, send)

    def _refusal(self, scope: Scope) -> tuple[PlainTextResponse, str] | None:
        current = mcp_token.stored()
        # The file can be read again, so a later failure is news.
        self.token_error = None
        if current is None:
            return PlainTextResponse("Not Found", status_code=404), "off"
        if not isinstance(self.allow_plain_http, bool):
            # Closes this endpoint only; the web app has nothing to do with it.
            # Reached only with a token, so it is quiet while MCP is off.
            if not self.setting_reported:
                self.setting_reported = True
                logger.error("MCP: [mcp] allow_plain_http must be true or false")
            response = PlainTextResponse("MCP is misconfigured", status_code=503)
            return response, "[mcp] allow_plain_http is not true or false"
        headers: dict[bytes, str] = {}
        for key, value in scope["headers"]:
            if key in headers and key in (b"host", b"origin", b"authorization"):
                response = PlainTextResponse("Repeated header", status_code=400)
                return response, "repeated header"
            headers[key] = value.decode("latin-1")
        refused = host_refusal(headers.get(b"host", ""), headers.get(b"origin"))
        if refused is not None:
            return refused, "foreign host or origin"
        if not (self.allow_plain_http or is_private(scope)):
            response = PlainTextResponse(
                "Use HTTPS, or set [mcp] allow_plain_http for a VPN", status_code=403
            )
            return response, "plain HTTP from another machine"
        scheme, _, token = headers.get(b"authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not mcp_token.matches(token.strip(), current):
            return _unauthorized(), "missing or wrong token"
        invalid = current.refusal()
        if invalid is not None:
            return _unauthorized(), f"token {invalid}"
        return None


def _unauthorized() -> PlainTextResponse:
    return PlainTextResponse(
        "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
    )


async def _until_disconnect(
    app: ASGIApp, scope: Scope, receive: Receive, send: Send
) -> None:
    """Serve one request, giving it up if the client goes away.

    A call still waiting its turn then leaves the queue. The SDK can do this
    itself only for clients on its newest protocol.
    """
    body = bytearray()
    more = True
    while more:
        message = await receive()
        if message["type"] == "http.disconnect":
            return
        body += message.get("body", b"")
        if len(body) > MAX_BODY:
            await PlainTextResponse("Too large", status_code=413)(scope, receive, send)
            return
        more = message.get("more_body", False)

    gone = anyio.Event()
    unread = [{"type": "http.request", "body": bytes(body), "more_body": False}]

    async def replay() -> Message:
        if unread:
            return unread.pop()
        await gone.wait()
        return {"type": "http.disconnect"}

    async with anyio.create_task_group() as tasks:

        async def watch() -> None:
            while (await receive())["type"] != "http.disconnect":
                pass
            gone.set()
            tasks.cancel_scope.cancel()

        tasks.start_soon(watch)
        await app(scope, replay, send)
        tasks.cancel_scope.cancel()


class Endpoint:
    """The route to mount and the lifespan that must run around it.

    The SDK app is built when the server starts,
    once every configuration source has been read.
    """

    def __init__(self) -> None:
        self._app: ASGIApp | None = None
        config_file = load_config()
        plain = config_file.section("mcp").get("allow_plain_http", False)
        self.log_dir = config_file.sync.log_dir
        self.path = path()
        self.guard = Guard(self._serve, allow_plain_http=plain)
        self.route = Route(self.path, self.guard)

    @asynccontextmanager
    async def lifespan(self, _host: object = None) -> AsyncIterator[None]:
        app = tools.build().streamable_http_app(
            streamable_http_path=self.path,
            stateless_http=True,
            json_response=True,
            # Guard checks Host and Origin, with Streamlit's own rules.
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            ),
        )
        # A mounted app's own lifespan never runs, so the host has to run it.
        handlers = calllog.start(self.log_dir)
        try:
            async with app.router.lifespan_context(app):
                self._app = app
                try:
                    yield
                finally:
                    self._app = None
        finally:
            self.guard.refused.flush()
            calllog.stop(handlers)

    async def _serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._app is None:
            await PlainTextResponse("Starting", status_code=503)(scope, receive, send)
            return
        await _until_disconnect(self._app, scope, receive, send)
