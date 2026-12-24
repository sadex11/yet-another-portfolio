"""SyncContext is a SourceCtx that also knows about the database and the run."""

import asyncio
import logging
import sqlite3
from pathlib import Path

import pytest

from yap.core.config import Config
from yap.core.sources.base import Fetch, SourceCtx
from yap.core.sources.http import HostLimits, fetch_with_retry
from yap.core.sync.context import SyncContext, sync_context


def bare_ctx(tmp_path: Path, **kwargs: object) -> SyncContext:
    """A context over a scratch database, without the config fixture."""
    return SyncContext(
        config=None,  # type: ignore[arg-type]
        db_path=tmp_path / "yap.db",
        session=None,
        limits=HostLimits(),
        today="2026-09-10",
        log=logging.getLogger("test"),
        **kwargs,  # type: ignore[arg-type]
    )


def test_sync_context_is_a_source_ctx(tmp_path: Path) -> None:
    ctx = bare_ctx(tmp_path)

    assert isinstance(ctx, SourceCtx)
    assert ctx.fetch is fetch_with_retry
    assert ctx.since is None and ctx.dry_run is False and ctx.asset_filter == ()


def test_sync_context_satisfies_source_ctx_statically(tmp_path: Path) -> None:
    """The assignment is the assertion: mypy checks every ``SourceCtx`` member."""
    source_ctx: SourceCtx = bare_ctx(tmp_path)

    assert source_ctx.today == "2026-09-10"
    assert source_ctx.limits.limits["justetf"] == 2
    assert source_ctx.log.name == "test"
    assert source_ctx.session is None


def test_fetch_is_interchangeable_with_the_base_fetch_alias(tmp_path: Path) -> None:
    """Both assignments are mypy's problem: the two spellings must not drift."""
    ctx = bare_ctx(tmp_path)

    as_alias: Fetch = ctx.fetch
    replacement: Fetch = fetch_with_retry
    ctx.fetch = replacement

    assert as_alias is fetch_with_retry
    assert ctx.fetch is replacement


def test_connect_opens_the_configured_database(tmp_path: Path) -> None:
    ctx = bare_ctx(tmp_path)

    conn = ctx.connect()
    try:
        assert isinstance(conn, sqlite3.Connection)
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


def test_connect_uses_db_path_over_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI already resolved the path; the env var must not override it."""
    monkeypatch.setenv("YAP_DB", str(tmp_path / "wrong.db"))
    ctx = bare_ctx(tmp_path)

    conn = ctx.connect()
    try:
        opened = Path(conn.execute("PRAGMA database_list").fetchone()[2])
    finally:
        conn.close()

    assert opened == tmp_path / "yap.db"
    assert not (tmp_path / "wrong.db").exists()


def test_wants_asset_is_true_without_a_filter(tmp_path: Path) -> None:
    assert bare_ctx(tmp_path).wants_asset("IJKL") is True


def test_wants_asset_applies_the_filter(tmp_path: Path) -> None:
    ctx = bare_ctx(tmp_path, asset_filter=("IJKL", "WRLD.DE"))

    assert ctx.wants_asset("IJKL") is True
    assert ctx.wants_asset("BTC") is False


def test_wants_asset_is_case_sensitive(tmp_path: Path) -> None:
    ctx = bare_ctx(tmp_path, asset_filter=("IJKL",))

    assert ctx.wants_asset("ijkl") is False


def test_make_ctx_builds_a_context_over_the_temporary_database(make_ctx) -> None:
    ctx = make_ctx(sync_overrides={"job_timeout_seconds": 7}, since="2024-01-01")

    assert ctx.config.sync.job_timeout_seconds == 7
    assert ctx.since == "2024-01-01"
    assert ctx.db_path.exists()


def test_sync_context_manager_opens_and_closes_the_session(
    config: Config, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}
    db = tmp_path / "yap.db"

    async def scenario() -> None:
        async with sync_context(
            config,
            db_path=db,
            today="2026-09-10",
            log=logging.getLogger("test"),
            since="2026-01-01",
        ) as ctx:
            seen["session"] = ctx.session
            seen["since"] = ctx.since
            seen["db_path"] = ctx.db_path
            seen["fetch"] = ctx.fetch
            assert ctx.session.closed is False

    asyncio.run(scenario())

    assert seen["since"] == "2026-01-01"
    assert seen["db_path"] == db
    assert seen["fetch"] is fetch_with_retry
    assert (
        getattr(seen["session"], "closed") is True
    ), "the session must be closed on exit"


def test_sync_context_closes_the_session_when_the_body_raises(
    config: Config, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    async def scenario() -> None:
        async with sync_context(
            config,
            db_path=tmp_path / "yap.db",
            today="2026-09-10",
            log=logging.getLogger("test"),
        ) as ctx:
            seen["session"] = ctx.session
            raise RuntimeError("job blew up")

    with pytest.raises(RuntimeError, match="job blew up"):
        asyncio.run(scenario())

    assert getattr(seen["session"], "closed") is True


def test_sync_context_normalises_the_asset_filter(
    config: Config, tmp_path: Path
) -> None:
    """A list from argparse becomes a tuple; blank entries are dropped."""
    seen: dict[str, object] = {}

    async def scenario() -> None:
        async with sync_context(
            config,
            db_path=tmp_path / "yap.db",
            today="2026-09-10",
            log=logging.getLogger("test"),
            dry_run=True,
            asset_filter=["IJKL", "", "BTC"],
        ) as ctx:
            seen["asset_filter"] = ctx.asset_filter
            seen["dry_run"] = ctx.dry_run

    asyncio.run(scenario())

    assert seen["asset_filter"] == ("IJKL", "BTC")
    assert seen["dry_run"] is True
