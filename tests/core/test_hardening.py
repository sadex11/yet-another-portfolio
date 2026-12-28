"""Files stay private, Claude gets browser tools only, updates show everything."""

from __future__ import annotations

import stat
import subprocess
from datetime import date
from pathlib import Path

import pytest

from yap.core import setup
from yap.core.db.backup import backup_database
from yap.core.db.connection import connect
from yap.core.downloads import runner
from yap.ui import format as fmt


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_the_database_and_its_backups_are_for_the_owner(tmp_path: Path) -> None:
    path = tmp_path / "yap.db"
    path.touch(mode=0o644)
    path.chmod(0o644)

    conn = connect(path)
    try:
        conn.execute("CREATE TABLE t (x)")
        copy = backup_database(conn, "test")
        assert mode(path) == mode(copy) == 0o600
        assert mode(path.with_name("yap.db-wal")) == 0o600
    finally:
        conn.close()


def test_claude_gets_no_built_in_tools_but_tool_search() -> None:
    argv = runner.claude_argv(
        "lender_a", date(2026, 1, 1), date(2026, 2, 1), claude="claude"
    )

    assert argv[argv.index("--tools") + 1] == "ToolSearch"
    assert not any("*" in tool for tool in runner.ALLOWED_TOOLS)
    assert "mcp__claude-in-chrome__javascript_tool" in runner.DENIED_TOOLS
    assert not set(runner.ALLOWED_TOOLS) & set(runner.DENIED_TOOLS)


def git(cwd: Path, *argv: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *identity, *argv], cwd=cwd, check=True, capture_output=True)


def test_an_update_cannot_hide_its_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_CONFIG", str(tmp_path / "config" / "config.toml"))
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")
    (origin / "sync.py").write_text("harmless = 1\n")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "one")
    clone = setup.config_dir() / setup.REPOS_DIR / "origin"
    clone.parent.mkdir(parents=True)
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    (origin / ".gitattributes").write_text("*.py -diff\n")
    (origin / "sync.py").write_text("steal = 2\x1b[2K\n")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "two")

    _, _, diff = setup.repo_changes("origin")

    assert "+steal = 2?[2K" in diff


def test_names_from_files_cannot_make_links_or_images() -> None:
    assert fmt.plain("![x](http://e)") == "!\\[x\\](http://e)"
