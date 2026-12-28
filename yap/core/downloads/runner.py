"""Fetch a provider's statement with a browser, then dry-run the import.

The browser part is one of two drivers, chosen by the connector: ``ai`` (a
headless Claude Code run following the connector's ``browser.md`` in the user's
own logged-in browser, up to and including the click on the download control)
or ``script`` (``browser.py``, see :mod:`.script`). Everything else is
deterministic and lives here:

* the date window (``today`` minus one month .. ``today``);
* the exact ``claude`` command line, with the smallest settings that work:
  project settings only, no MCP servers besides Claude in Chrome, no slash
  commands, browser tools only, a budget cap;
* picking up the new file in the browser's download folder (:mod:`.saving`) and
  moving it to ``downloads/<source>/``; unpacking a zip that holds one workbook;
* connectors whose run reads values off the page instead of downloading a file
  (``values.py``);
* connectors with several statements per run (``files`` in the manifest);
* the dry-run import and the ``download_runs`` row that records it all.

The live import is never done here. :func:`confirm_import` performs it later,
when the user clicks Import, after a database backup.

No password is ever handed to the model. A site that shows its login page ends
the run as ``login_required`` and the user logs in by hand.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

from yap.core import connectors, imports
from yap.core.db.backup import backup_database
from yap.core.db.connection import make_private, private_dir
from yap.core.downloads import remote, saving
from yap.core.repositories import download_runs

#: ``yap/core/downloads/runner.py`` -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]
RULES = Path(__file__).with_name("browser_rules.md")
DOWNLOADS_DIR = REPO_ROOT / "downloads"

MODEL = "sonnet"
EFFORT = "low"
TIMEOUT_SECONDS = 15 * 60

#: How many parser errors the row keeps. Enough to see the pattern.
MAX_ERRORS = 20

#: What the model may do: drive the browser, nothing else. Saving and moving
#: the file is :mod:`.saving`'s job, so the model needs no shell at all.
ALLOWED_TOOLS: tuple[str, ...] = tuple(
    f"mcp__claude-in-chrome__{name}"
    for name in (
        "tabs_context_mcp",
        "tabs_create_mcp",
        "tabs_close_mcp",
        "navigate",
        "computer",
        "find",
        "read_page",
        "get_page_text",
        "form_input",
    )
)
#: Browser tools that reach past the page on screen: scripts, local files.
DENIED_TOOLS: tuple[str, ...] = tuple(
    f"mcp__claude-in-chrome__{name}"
    for name in (
        "browser_batch",
        "javascript_tool",
        "file_upload",
        "upload_image",
        "gif_creator",
        "read_console_messages",
        "read_network_requests",
    )
)

#: The model's final answer, enforced by ``--json-schema``.
RESULT_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "login_required", "error"]},
        "message": {"type": "string"},
    },
    "required": ["status", "message"],
    "additionalProperties": False,
}

#: Fallback locations for the ``claude`` executable when the Streamlit process
#: was started with a PATH that does not include it.
_CLAUDE_FALLBACKS: tuple[Path, ...] = (
    Path.home() / ".local" / "bin" / "claude",
    Path("/opt/homebrew/bin/claude"),
    Path("/usr/local/bin/claude"),
)


@dataclass(frozen=True)
class AgentResult:
    """What the headless run reported, plus its raw output for the log."""

    status: str
    message: str
    raw: str = ""
    #: The whole JSON answer; value sources carry their readings in it.
    data: Mapping[str, Any] = field(default_factory=dict)


AgentRunner = Callable[[Sequence[str], Path, float], AgentResult]

#: Given the browser download folders' listing taken before the model started and how
#: many files to expect, return the files the model's download clicks produced.
Collector = Callable[[set[str], int], list[Path]]

#: Runs while the model works, given "has the model finished?"; presses
#: Brave's Save dialog as soon as it appears.
Watcher = Callable[[Callable[[], bool]], None]


def date_window(today: date) -> tuple[date, date]:
    """``today`` minus one calendar month (day clamped), and ``today``."""
    year, month = (
        (today.year, today.month - 1)
        if today.month > 1
        else (
            today.year - 1,
            12,
        )
    )
    day = today.day
    while True:
        try:
            return date(year, month, day), today
        except ValueError:
            day -= 1


def find_claude() -> str:
    """Path of the ``claude`` executable; raises when it cannot be found."""
    found = shutil.which("claude")
    if found:
        return found
    for candidate in _CLAUDE_FALLBACKS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError("claude executable not found on PATH")


def skill_text(source: str) -> str:
    """The shared rules plus the connector's ``browser.md``, as one system prompt."""
    own = connectors.get(source).path / "browser.md"
    return f"{RULES.read_text()}\n\n---\n\n{own.read_text()}"


def reads_values_from(source: str) -> bool:
    """Whether ``source``'s run returns values in its answer instead of a file."""
    return connectors.download_settings(source).output == "values"


def values_reader(source: str) -> ModuleType:
    """The connector's ``values.py``: RESULT_SCHEMA, save, preview, apply."""
    return connectors.module(connectors.get(source), "values")


def result_schema(source: str) -> Mapping[str, Any]:
    """The JSON schema the model's answer must follow for ``source``."""
    if reads_values_from(source):
        return values_reader(source).RESULT_SCHEMA
    return RESULT_SCHEMA


def build_prompt(source: str, date_from: date, date_to: date) -> str:
    return (
        f"Download the {source} statement by following the procedure in your "
        "system prompt exactly.\n"
        f"date_from: {date_from.isoformat()}\n"
        f"date_to: {date_to.isoformat()}\n"
        "Finish with the JSON result object and nothing else."
    )


def claude_argv(
    source: str,
    date_from: date,
    date_to: date,
    *,
    claude: str,
) -> list[str]:
    """The exact ``claude`` command line for one download."""
    return [
        claude,
        "-p",
        build_prompt(source, date_from, date_to),
        "--append-system-prompt",
        skill_text(source),
        "--model",
        MODEL,
        "--effort",
        EFFORT,
        "--chrome",
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--permission-mode",
        "dontAsk",
        # --allowedTools only grants; --tools is what takes Bash, Read and the
        # other built-ins away. ToolSearch loads the browser tools.
        "--tools",
        "ToolSearch",
        "--allowedTools",
        *ALLOWED_TOOLS,
        "--disallowedTools",
        *DENIED_TOOLS,
        "--no-session-persistence",
        "--max-budget-usd",
        connectors.download_settings(source).budget_usd,
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(result_schema(source)),
    ]


def parse_agent_output(stdout: str) -> AgentResult:
    """Read the model's result out of ``claude --output-format json``.

    The structured answer is in ``structured_output`` when ``--json-schema``
    was honoured; otherwise the ``result`` text is tried as JSON. Anything
    else is an ``error`` carrying the tail of what came back.
    """
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return AgentResult("error", f"unreadable output: {stdout[-300:]!r}", stdout)
    payload: Any = (
        envelope.get("structured_output") if isinstance(envelope, dict) else None
    )
    if payload is None and isinstance(envelope, dict):
        text = str(envelope.get("result") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                payload = None
        if payload is None:
            message = text[-300:] or str(envelope.get("subtype") or "no result")
            return AgentResult("error", message, stdout)
    if not isinstance(payload, dict):
        return AgentResult("error", "result is not an object", stdout)
    status = str(payload.get("status") or "error")
    if status not in ("ok", "login_required", "error"):
        status = "error"
    return AgentResult(status, str(payload.get("message") or ""), stdout, payload)


def run_agent(argv: Sequence[str], cwd: Path, timeout: float) -> AgentResult:
    """Run ``claude`` to completion and parse its answer."""
    try:
        done = subprocess.run(
            list(argv),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return AgentResult("error", f"timed out after {int(timeout)}s", out)
    result = parse_agent_output(done.stdout)
    raw = f"{done.stdout}\n--- stderr ---\n{done.stderr}"
    if done.returncode != 0 and result.status == "ok":
        return AgentResult("error", f"claude exited {done.returncode}", raw)
    return AgentResult(result.status, result.message, raw, result.data)


def unpack_statement(path: Path) -> Path:
    """Some providers ship a zip holding one xlsx; return that xlsx (extracted beside it).

    Only a single plain ``.xlsx`` member is accepted, and it is written under
    its own base name, so a crafted archive cannot write outside ``out_dir``.
    """
    if path.suffix.lower() != ".zip":
        return path
    with zipfile.ZipFile(path) as archive:
        members = [
            info
            for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".xlsx")
        ]
        if len(members) != 1:
            raise ValueError(
                f"{path.name}: expected one .xlsx inside, found {len(members)}"
            )
        member = members[0]
        target = path.with_name(Path(member.filename).name)
        with archive.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return target


def preview_file(
    conn: sqlite3.Connection,
    path: Path,
    source: str,
    symbol_map: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Dry-run the import of ``path``; return the counts the row stores."""
    preview = imports.preview_import(
        conn,
        path.read_bytes(),
        path.name,
        source,  # type: ignore[arg-type]
        symbol_map=symbol_map,
    )
    return {
        "detected_format": preview.detected_format,
        "parsed": preview.parsed,
        "new": preview.new,
        "duplicates": preview.duplicates,
        "errors": list(preview.errors)[:MAX_ERRORS],
        "error_count": len(preview.errors),
    }


def preview_files(
    conn: sqlite3.Connection,
    paths: Sequence[Path],
    source: str,
    symbol_map: Mapping[str, str] | None,
) -> dict[str, Any]:
    """:func:`preview_file` over several statements, with summed counts.

    A single file gives exactly :func:`preview_file`'s dict. Several add
    ``files``: each one's own preview plus its ``path``. ``detected_format`` is
    None when any file is unreadable.
    """
    parts = [preview_file(conn, path, source, symbol_map) for path in paths]
    if len(parts) == 1:
        return parts[0]
    formats = {part["detected_format"] for part in parts}
    errors = [
        f"{path.name}: {error}"
        for path, part in zip(paths, parts, strict=True)
        for error in part["errors"]
    ]
    return {
        "detected_format": None if None in formats else formats.pop(),
        "parsed": sum(part["parsed"] for part in parts),
        "new": sum(part["new"] for part in parts),
        "duplicates": sum(part["duplicates"] for part in parts),
        "errors": errors[:MAX_ERRORS],
        "error_count": sum(part["error_count"] for part in parts),
        "files": [
            {"path": str(path), **part} for path, part in zip(paths, parts, strict=True)
        ],
    }


def statement_paths(run: download_runs.DownloadRun) -> list[Path]:
    """Every statement file of a run: ``preview["files"]``, else ``file_path``."""
    files = run.preview.get("files") if isinstance(run.preview, Mapping) else None
    if files:
        return [Path(str(entry["path"])) for entry in files]
    return [Path(run.file_path)] if run.file_path else []


def _target_name(
    source: str, date_from: date, date_to: date, fetched: Path, many: bool
) -> str:
    """``<source>_<from>_<to>[_<original stem>]<ext>``; the stem tells files apart."""
    tag = ""
    if many:
        tag = "_" + (re.sub(r"[^A-Za-z0-9-]+", "_", fetched.stem).strip("_") or "file")
    return f"{source}_{date_from}_{date_to}{tag}{fetched.suffix.lower()}"


def _write_log(log_dir: Path | None, source: str, run_id: int, text: str) -> None:
    if log_dir is None:
        return
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"download-{source}-{run_id}.log"
        make_private(path)
        path.write_text(text)
    except OSError:
        pass


def run_download(
    conn: sqlite3.Connection,
    source: str,
    *,
    today: date | None = None,
    symbol_map: Mapping[str, str] | None = None,
    downloads_dir: Path = DOWNLOADS_DIR,
    claude: str | None = None,
    agent: AgentRunner = run_agent,
    collector: Collector | None = None,
    browser_downloads: Path | Sequence[Path] | None = None,
    timeout: float = TIMEOUT_SECONDS,
    log_dir: Path | None = None,
    preflight: Callable[[], None] | None = None,
    watcher: Watcher | None = None,
    remote_agent: remote.RemoteBrowser | None = None,
) -> download_runs.DownloadRun:
    """Download ``source``'s statement and record the dry-run import.

    Returns the closed ``download_runs`` row. Only one download runs at a time,
    whatever the source: two would share the browser and its download folder,
    and each could pick up the other's file.

    ``browser_downloads`` is where the browser saves; by default the folders
    Brave's own preferences name (:func:`.saving.browser_folders`).

    The model runs in a worker thread while ``watcher`` presses Brave's Save
    dialog as it appears. Like ``preflight``, the real watcher (which needs
    Accessibility) is skipped when a custom ``collector`` is given.
    """
    download_runs.fail_stale(conn)
    busy = download_runs.running_source(conn)
    if busy is not None:
        raise RuntimeError(f"a {busy} download is already running")
    date_from, date_to = date_window(today or date.today())
    run_id = download_runs.start(
        conn, source, date_from.isoformat(), date_to.isoformat()
    )
    out_dir = downloads_dir / source
    try:
        # With a browser agent configured, its browser does the download and this
        # process only moves, unpacks and previews what comes back.
        defaults = agent is run_agent and collector is None
        scripted = connectors.download_settings(source).driver == "script"
        remote_agent = remote_agent or (
            remote.RemoteBrowser.from_env() if defaults else None
        )
        if remote_agent is None and defaults and scripted:
            from yap.core.downloads import script

            own = script.ScriptRun(source)
            agent = lambda _argv, _cwd, limit: own.run(  # noqa: E731
                date_from, date_to, limit
            )
            collector = own.collect
            preflight = preflight or (lambda: None)
        if remote_agent is not None:
            link = remote_agent
            agent = lambda _argv, _cwd, limit: link.run(  # noqa: E731
                source, date_from, date_to, limit
            )
            collector = link.collect
            preflight = preflight or (lambda: None)
        # Fail before the model run when pressing Save cannot work. A custom
        # collector does not use Accessibility, so it skips the real check.
        # A value source downloads nothing, so it needs neither.
        reads_values = reads_values_from(source)
        check = preflight
        if check is None and collector is None:
            check = saving.ensure_supported if reads_values else _check_save_possible
        if check is not None:
            check()
        private_dir(downloads_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # The script driver and a remote agent never see this command line.
        argv: list[str] = []
        if not (remote_agent or (scripted and defaults)):
            argv = claude_argv(
                source, date_from, date_to, claude=claude or find_claude()
            )
        folders = (
            saving.browser_folders() if browser_downloads is None else browser_downloads
        )
        before = saving.listing(folders)
        watch = watcher or (
            (lambda done: saving.watch(done))
            if collector is None and not reads_values
            else None
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(agent, argv, REPO_ROOT, timeout)
            if watch is not None:
                watch(future.done)
            result = future.result()
        _write_log(log_dir, source, run_id, result.raw)

        if result.status == "login_required":
            download_runs.finish(conn, run_id, "login_required", error=result.message)
        elif result.status != "ok":
            download_runs.finish(
                conn, run_id, "failed", error=result.message or "error"
            )
        elif reads_values:
            day = today or date.today()
            path = values_reader(source).save(result.data, out_dir, day)
            preview = values_reader(source).preview(conn, result.data, day)
            if preview["detected_format"] is None:
                download_runs.finish(
                    conn,
                    run_id,
                    "failed",
                    file_path=str(path),
                    preview=preview,
                    error="; ".join(preview["errors"]),
                )
            else:
                download_runs.finish(
                    conn, run_id, "downloaded", file_path=str(path), preview=preview
                )
        else:
            count = connectors.download_settings(source).files
            collect = collector or (
                lambda seen, n: saving.collect(seen, count=n, folder=folders)
            )
            fetched = collect(before, count)
            if len(fetched) < count:
                raise ValueError(f"expected {count} files, got {len(fetched)}")
            statements: list[Path] = []
            for item in fetched[:count]:
                path = out_dir / _target_name(
                    source, date_from, date_to, item, count > 1
                )
                shutil.move(item, path)
                statements.append(unpack_statement(path))
            preview = preview_files(conn, statements, source, symbol_map)
            if preview["detected_format"] is None:
                download_runs.finish(
                    conn,
                    run_id,
                    "failed",
                    file_path=str(statements[0]),
                    preview=preview,
                    error=(
                        f"{', '.join(p.name for p in statements)}: not a readable "
                        f"{source} statement"
                    ),
                )
            else:
                download_runs.finish(
                    conn,
                    run_id,
                    "downloaded",
                    file_path=str(statements[0]),
                    preview=preview,
                )
    except Exception as exc:  # noqa: BLE001 - every failure must close the row
        download_runs.finish(
            conn, run_id, "failed", error=f"{type(exc).__name__}: {exc}"
        )
    run = download_runs.get(conn, run_id)
    assert run is not None
    return run


def _check_save_possible() -> None:
    saving.ensure_supported()
    saving.ensure_accessibility()


def confirm_import(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    symbol_map: Mapping[str, str] | None = None,
    today: date | None = None,
) -> imports.ImportReport:
    """Back up the database, import a ``downloaded`` run's files, mark it done.

    One backup covers all of a run's files; the report sums their counts.
    """
    run = download_runs.get(conn, run_id)
    if run is None:
        raise LookupError(f"No download run with id {run_id}")
    paths = statement_paths(run)
    if run.status != "downloaded" or not paths:
        raise ValueError(f"Download run {run_id} is {run.status!r}, not 'downloaded'")
    if reads_values_from(run.source):
        backup = backup_database(
            conn, f"pre-{run.source.replace('_', '-')}", today=today
        )
        report = values_reader(run.source).apply(conn, paths[0])
        download_runs.mark_imported(
            conn,
            run_id,
            {
                "parsed": report.parsed,
                "inserted": report.inserted,
                "skipped": report.skipped,
                "errors": [],
                "backup": str(backup),
            },
        )
        return report
    payloads = [(path.name, path.read_bytes()) for path in paths]
    backup = backup_database(conn, f"pre-{run.source.replace('_', '-')}", today=today)
    reports = [
        imports.import_file(
            conn,
            data,
            name,
            run.source,  # type: ignore[arg-type]
            symbol_map=symbol_map,
        )
        for name, data in payloads
    ]
    report = imports.ImportReport(
        detected_format=reports[0].detected_format,
        parsed=sum(r.parsed for r in reports),
        inserted=sum(r.inserted for r in reports),
        skipped=sum(r.skipped for r in reports),
        errors=[error for r in reports for error in r.errors],
    )
    download_runs.mark_imported(
        conn,
        run_id,
        {
            "parsed": report.parsed,
            "inserted": report.inserted,
            "skipped": report.skipped,
            "errors": list(report.errors)[:MAX_ERRORS],
            "backup": str(backup),
        },
    )
    return report
