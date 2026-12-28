"""The MCP endpoint over real HTTP, served by an in-process ASGI transport."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from starlette.applications import Starlette
from starlette.testclient import TestClient

from yap.core import mcp_token
from yap.core.db.connection import connect
from yap.core.db.schema import ensure_schema
from yap.mcp_server.http import Endpoint

HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture(autouse=True)
def own_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("YAP_DB", str(tmp_path / "yap.db"))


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
            "/mcp",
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
    assert [tool["name"] for tool in tools] == ["get_data_status"]
    assert tools[0]["annotations"]["readOnlyHint"] is True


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


def test_a_foreign_host_or_origin_is_refused() -> None:
    token = mcp_token.create()

    assert call("tools/list", {}, token=token, host="evil.test").status_code == 421
    foreign = {"Origin": "http://evil.test"}
    assert call("tools/list", {}, token=token, headers=foreign).status_code == 403


def test_a_host_streamlit_allows_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st, "get_option", lambda _name: ["pi"])

    response = call("tools/list", {}, token=mcp_token.create(), host="pi:8501")

    assert response.status_code == 200, response.text
