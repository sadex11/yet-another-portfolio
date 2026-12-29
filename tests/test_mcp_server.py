"""The MCP endpoint over real HTTP, served by an in-process ASGI transport."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import partial
import stat
import threading
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from streamlit import config
from starlette.applications import Starlette
from starlette.testclient import TestClient

from yap.core import mcp_token
from yap.core.db.connection import connect
from yap.core.db.schema import ensure_schema
from yap.mcp_server import calllog, tools
from yap.mcp_server.http import Endpoint, Guard, host_refusal
from yap.mcp_server.tools import MAX_WAITING, Reader

HEADERS = {"Accept": "application/json, text/event-stream"}


def set_options(monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]) -> None:
    """Streamlit options for one test; every other option stays as it is."""
    real = config.get_option
    monkeypatch.setattr(
        config,
        "get_option",
        lambda name: options[name] if name in options else real(name),
    )


def write_config(tmp_path: Path, extra: str = "") -> None:
    (tmp_path / "config.toml").write_text(
        f'[sync]\nlog_dir = "{tmp_path / "logs"}"\n{extra}'
    )


@pytest.fixture(autouse=True)
def own_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("YAP_DB", str(tmp_path / "yap.db"))
    write_config(tmp_path)
    set_options(monkeypatch, {"server.allowedHosts": ["localhost", "127.0.0.1"]})


def call(
    method: str,
    params: Mapping[str, Any],
    *,
    token: str | None = None,
    host: str = "localhost:8501",
    headers: Mapping[str, str] | None = None,
    client_host: str = "127.0.0.1",
    scheme: str = "http",
) -> Any:
    endpoint = Endpoint()
    app = Starlette(routes=[endpoint.route], lifespan=endpoint.lifespan)
    sent = {**HEADERS, **(headers or {})}
    if token is not None:
        sent["Authorization"] = f"Bearer {token}"
    with TestClient(
        app, base_url=f"{scheme}://{host}", client=(client_host, 50000)
    ) as client:
        return client.post(
            endpoint.path,
            headers=sent,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        )


def status_call(token: str) -> dict[str, Any]:
    response = call(
        "tools/call", {"name": "get_data_status", "arguments": {}}, token=token
    )
    assert response.status_code == 200, response.text
    return response.json()["result"]


def test_without_a_token_file_there_is_no_endpoint() -> None:
    assert call("tools/list", {}, token="anything").status_code == 404


def test_a_missing_or_wrong_token_is_refused() -> None:
    mcp_token.create()

    assert call("tools/list", {}).status_code == 401
    assert call("tools/list", {}, token="wrong").status_code == 401


def test_a_damaged_token_file_lets_nobody_in() -> None:
    mcp_token.token_path().write_text("broken")

    assert call("tools/list", {}, token="broken").status_code == 401


def test_the_tools_are_listed_as_read_only() -> None:
    response = call("tools/list", {}, token=mcp_token.create())

    assert response.status_code == 200, response.text
    tools = response.json()["result"]["tools"]
    assert sorted(tool["name"] for tool in tools) == [
        "get_allocation",
        "get_contribution",
        "get_data_status",
        "get_income",
        "get_overview",
        "get_performance",
        "get_positions",
        "list_transactions",
    ]
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools)


def test_data_status_on_an_empty_database(tmp_path: Path) -> None:
    conn = connect(tmp_path / "yap.db")
    ensure_schema(conn)
    conn.close()

    result = status_call(mcp_token.create())

    assert not result.get("isError"), result
    assert result["structuredContent"]["transaction_count"] == 0
    assert result["structuredContent"]["stale"] == "no_prices"


def test_a_missing_database_is_reported_and_not_created(tmp_path: Path) -> None:
    result = status_call(mcp_token.create())

    assert result["isError"]
    assert "init-db" in result["content"][0]["text"]
    assert not (tmp_path / "yap.db").exists()


@pytest.mark.parametrize("content", [b"", b"not a database" * 100])
def test_an_unusable_database_is_explained_without_its_path(
    tmp_path: Path, content: bytes
) -> None:
    (tmp_path / "yap.db").write_bytes(content)

    result = status_call(mcp_token.create())

    assert result["isError"]
    assert "init-db" in result["content"][0]["text"]
    assert str(tmp_path) not in result["content"][0]["text"]


def test_a_foreign_host_or_origin_is_refused() -> None:
    token = mcp_token.create()

    assert call("tools/list", {}, token=token, host="evil.test").status_code == 421
    foreign = {"Origin": "http://evil.test"}
    assert call("tools/list", {}, token=token, headers=foreign).status_code == 403


def test_a_host_streamlit_allows_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    set_options(monkeypatch, {"server.allowedHosts": ["*.example.com", "pi"]})
    token = mcp_token.create()

    for host in ("pi:8501", "a.example.com", "localhost:1"):
        response = call("tools/list", {}, token=token, host=host)
        assert response.status_code == 200, (host, response.text)
    assert call("tools/list", {}, token=token, host="example.org").status_code == 421


def test_an_ipv6_host_is_matched_without_its_brackets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_options(monkeypatch, {"server.allowedHosts": ["fd00::1"]})

    assert host_refusal("[fd00::1]:8501", None) is None
    assert host_refusal("[::1]:8501", "http://[::1]:8501") is None
    assert host_refusal("[fd00::2]:8501", None) is not None


def test_the_path_follows_the_base_url_path(monkeypatch: pytest.MonkeyPatch) -> None:
    set_options(monkeypatch, {"server.baseUrlPath": "/yap/"})

    assert Endpoint().path == "/yap/mcp"


@pytest.mark.parametrize(
    "name",
    [
        "get_overview",
        "get_positions",
        "get_performance",
        "get_contribution",
        "get_allocation",
        "get_income",
        "list_transactions",
    ],
)
def test_every_tool_answers_on_an_empty_database(tmp_path: Path, name: str) -> None:
    conn = connect(tmp_path / "yap.db")
    ensure_schema(conn)
    conn.close()

    response = call(
        "tools/call", {"name": name, "arguments": {}}, token=mcp_token.create()
    )

    result = response.json()["result"]
    assert not result.get("isError"), result


def test_a_bad_argument_is_explained(tmp_path: Path) -> None:
    conn = connect(tmp_path / "yap.db")
    ensure_schema(conn)
    conn.close()

    response = call(
        "tools/call",
        {"name": "get_overview", "arguments": {"from_date": "last year"}},
        token=mcp_token.create(),
    )

    result = response.json()["result"]
    assert result["isError"]
    assert "YYYY-MM-DD" in result["content"][0]["text"]


def test_queries_run_one_at_a_time_and_the_queue_is_short(tmp_path: Path) -> None:
    ensure_schema(conn := connect(tmp_path / "yap.db"))
    conn.close()
    running: list[int] = []
    most: list[int] = []
    refused: list[str] = []
    lock = threading.Lock()

    def slow(_conn: object) -> None:
        with lock:
            running.append(1)
            most.append(len(running))
        time.sleep(0.02)
        with lock:
            running.pop()

    async def main() -> None:
        read = Reader()

        async def one() -> None:
            try:
                await read(slow)
            except ToolError as exc:
                refused.append(str(exc))

        async with anyio.create_task_group() as tasks:
            for _ in range(MAX_WAITING + 4):
                tasks.start_soon(one)

    anyio.run(main)

    assert max(most) == 1
    assert refused and "busy" in refused[0]


def test_an_empty_allowed_list_means_local_names_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_options(monkeypatch, {"server.allowedHosts": []})

    assert host_refusal("localhost:8501", None) is None
    assert host_refusal("evil.test", "http://evil.test") is not None
    assert host_refusal("evil.test@localhost", None) is not None


def test_an_unexpected_error_does_not_quote_the_data(tmp_path: Path) -> None:
    ensure_schema(conn := connect(tmp_path / "yap.db"))
    conn.close()

    def broken(_conn: object) -> None:
        raise ValueError("could not convert 'account 12345' to float")

    async def main() -> None:
        with pytest.raises(ToolError) as caught:
            await Reader()(broken)
        assert "12345" not in str(caught.value)

    anyio.run(main)


async def post(
    app: Any, token: str, leave: anyio.Event, *, newest_protocol: bool
) -> None:
    """One tool call over bare ASGI, by a client that goes when ``leave`` is set."""
    params: dict[str, Any] = {"name": "get_data_status", "arguments": {}}
    headers = {
        **HEADERS,
        "Host": "localhost",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    if newest_protocol:
        prefix = "io.modelcontextprotocol/"
        params["_meta"] = {
            f"{prefix}protocolVersion": "2026-07-28",
            f"{prefix}clientInfo": {"name": "test", "version": "1"},
            f"{prefix}clientCapabilities": {},
        }
        headers.update(
            {
                "Mcp-Protocol-Version": "2026-07-28",
                "Mcp-Method": "tools/call",
                "Mcp-Name": "get_data_status",
            }
        )
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    ).encode()
    unread = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> Any:
        if unread:
            return unread.pop()
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(_message: Any) -> None:
        pass

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "root_path": "",
        "query_string": b"",
        "scheme": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
    }
    await app(scope, receive, send)


@pytest.mark.parametrize("newest_protocol", [False, True])
def test_a_client_that_leaves_gives_up_its_place(
    monkeypatch: pytest.MonkeyPatch, newest_protocol: bool
) -> None:
    ran: list[int] = []
    release = threading.Event()

    def slow(_function: object) -> dict[str, Any]:
        ran.append(1)
        release.wait(5)
        return {}

    monkeypatch.setattr(tools, "_query", slow)
    token = mcp_token.create()

    async def main() -> None:
        endpoint = Endpoint()
        app = Starlette(routes=[endpoint.route])
        stays, leaves = anyio.Event(), anyio.Event()
        async with endpoint.lifespan(), anyio.create_task_group() as tasks:
            for gone in (stays, leaves):
                tasks.start_soon(
                    partial(post, app, token, gone, newest_protocol=newest_protocol)
                )
                await anyio.sleep(0.3)
            leaves.set()
            await anyio.sleep(0.3)
            release.set()

    anyio.run(main)

    assert len(ran) == 1


def test_another_machine_needs_https_unless_plain_http_is_allowed(
    tmp_path: Path,
) -> None:
    token = mcp_token.create()
    away = "192.0.2.7"

    refused = call("tools/list", {}, token=token, client_host=away)
    assert refused.status_code == 403
    secure = call("tools/list", {}, token=token, client_host=away, scheme="https")
    assert secure.status_code == 200
    write_config(tmp_path, "[mcp]\nallow_plain_http = true\n")
    assert call("tools/list", {}, token=token, client_host=away).status_code == 200


def test_an_expired_token_is_refused() -> None:
    token = mcp_token.create(days=1, now=datetime(2020, 1, 1, tzinfo=UTC))

    assert call("tools/list", {}, token=token).status_code == 401


def test_calls_and_refusals_are_logged_without_the_token(tmp_path: Path) -> None:
    ensure_schema(conn := connect(tmp_path / "yap.db"))
    conn.close()
    token = mcp_token.create()

    call("tools/list", {}, token="wrong-secret")
    for name, arguments in (
        ("get_overview", {"currency": "EUR"}),
        ("get_overview", {"from_date": "x\nFAKE line " + "y" * 500}),
        ("no_such_tool", {}),
    ):
        call("tools/call", {"name": name, "arguments": arguments}, token=token)

    log = tmp_path / "logs" / "mcp.log"
    lines = log.read_text().splitlines()
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert len(lines) == 4
    assert "status=401" in lines[0] and "missing or wrong token" in lines[0]
    assert "tool='get_overview'" in lines[1] and "outcome=ok" in lines[1]
    assert "client=127.0.0.1" in lines[1] and "'currency': 'EUR'" in lines[1]
    assert "outcome=error:" in lines[2] and len(lines[2]) < 400
    assert "tool='no_such_tool'" in lines[3] and "outcome=error:" in lines[3]
    assert token not in log.read_text() and "wrong-secret" not in log.read_text()


def test_a_flood_of_refusals_does_not_fill_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    refused = calllog.Refusals()
    handlers = calllog.start(tmp_path / "logs")
    for _ in range(calllog.REFUSALS_PER_HOUR * 3):
        refused("192.0.2.7", 401, "missing or wrong token")
    refused.flush()
    calllog.stop(handlers)

    lines = (tmp_path / "logs" / "mcp.log").read_text().splitlines()
    assert len(lines) == calllog.REFUSALS_PER_HOUR + 1
    assert f"{calllog.REFUSALS_PER_HOUR * 2} more requests" in lines[-1]


@pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Real-IP", "Forwarded", "Via"])
def test_a_forwarded_request_from_this_machine_needs_https(header: str) -> None:
    token = mcp_token.create()
    forwarded = {header: "192.0.2.7"}

    plain = call("tools/list", {}, token=token, headers=forwarded)
    secure = call("tools/list", {}, token=token, headers=forwarded, scheme="https")

    assert plain.status_code == 403 and secure.status_code == 200


def test_a_wrong_http_setting_closes_only_this_endpoint(tmp_path: Path) -> None:
    write_config(tmp_path, '[mcp]\nallow_plain_http = "yes"\n')

    response = call("tools/list", {}, token=mcp_token.create())

    assert response.status_code == 503


def test_a_call_cannot_write_much_into_the_log(tmp_path: Path) -> None:
    handlers = calllog.start(tmp_path / "logs")
    nested: list[Any] = [[["x" * 120] * 10] * 10] * 10
    calllog.call(
        "127.0.0.1",
        "get_overview",
        {f"k{n}": nested for n in range(10)} | {"big": 10**4000},
        "ok",
        0.1,
    )
    calllog.call("1.2.3.4 outcome=ok\n" + "x" * 500, "t", {}, "ok", 0.1)
    calllog.stop(handlers)

    first, second = (tmp_path / "logs" / "mcp.log").read_text().splitlines()
    assert len(first) < 700
    assert "client='1.2.3.4 outcome=ok xxx" in second and len(second) < 250


def test_a_wrong_setting_is_reported_once_not_per_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def app(*_: object) -> None:
        pass

    mcp_token.create()
    guard = Guard(app, allow_plain_http="yes")
    scope = {"type": "http", "headers": [], "client": ("192.0.2.7", 1)}
    for _ in range(3):
        guard._refusal(scope)
        anyio.run(guard, scope, None, _swallow)

    assert caplog.text.count("must be true or false") == 1


async def _swallow(_message: object) -> None:
    pass


def test_an_old_token_file_is_named_in_the_log(tmp_path: Path) -> None:
    mcp_token.token_path().write_text("0" * 64 + "\n")

    call("tools/list", {}, token="anything")

    assert "older version" in (tmp_path / "logs" / "mcp.log").read_text()


def test_a_broken_token_file_is_reported_once_not_per_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def app(*_: object) -> None:
        pass

    mcp_token.token_path().write_text("broken")
    guard = Guard(app)
    scope = {"type": "http", "headers": [], "client": ("192.0.2.7", 1)}
    for _ in range(3):
        anyio.run(guard, scope, None, _swallow)
    assert caplog.text.count("is damaged") == 1

    # Repaired and broken again is a new failure.
    mcp_token.create()
    anyio.run(guard, scope, None, _swallow)
    mcp_token.token_path().write_text("broken")
    anyio.run(guard, scope, None, _swallow)
    assert caplog.text.count("is damaged") == 2


def test_a_wrong_setting_is_not_mentioned_while_mcp_is_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def app(*_: object) -> None:
        pass

    scope = {"type": "http", "headers": [], "client": ("192.0.2.7", 1)}
    anyio.run(Guard(app, allow_plain_http="yes"), scope, None, _swallow)

    assert "allow_plain_http" not in caplog.text
