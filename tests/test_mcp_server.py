"""The MCP endpoint over real HTTP, served by an in-process ASGI transport."""

from __future__ import annotations

from collections.abc import Mapping
import threading
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from streamlit import config
from starlette.applications import Starlette
from starlette.testclient import TestClient

from yap.core import mcp_token
from yap.core.db.connection import connect
from yap.core.db.schema import ensure_schema
from yap.mcp_server.http import Endpoint, host_refusal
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


@pytest.fixture(autouse=True)
def own_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("YAP_DB", str(tmp_path / "yap.db"))
    set_options(monkeypatch, {"server.allowedHosts": ["localhost", "127.0.0.1"]})


def call(
    method: str,
    params: Mapping[str, Any],
    *,
    token: str | None = None,
    host: str = "localhost:8501",
    headers: Mapping[str, str] | None = None,
) -> Any:
    endpoint = Endpoint()
    app = Starlette(routes=[endpoint.route], lifespan=endpoint.lifespan)
    sent = {**HEADERS, **(headers or {})}
    if token is not None:
        sent["Authorization"] = f"Bearer {token}"
    with TestClient(app, base_url=f"http://{host}") as client:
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


def test_an_abandoned_request_is_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK only does this when asked to."""
    seen: dict[str, Any] = {}
    real = MCPServer.streamable_http_app

    def spy(self: MCPServer, **options: Any) -> Any:
        seen.update(options)
        return real(self, **options)

    monkeypatch.setattr(MCPServer, "streamable_http_app", spy)
    call("tools/list", {}, token=mcp_token.create())

    assert seen["json_cancel_on_disconnect"] is True
