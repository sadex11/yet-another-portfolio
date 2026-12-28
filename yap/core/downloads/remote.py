"""Run the browser half of a download on another machine.

The browser, with its logins, is often not on the machine that serves the app
(a home server, say). The server then asks a small agent on the browser's
machine to do that half and send the files back. Moving, unpacking, the dry-run
preview and the Import click stay on the server, next to the database.

* :class:`RemoteBrowser` is the server side, used when ``YAP_AGENT`` is set:

  - ``http://host:8765`` talks to the agent directly, with ``YAP_AGENT_TOKEN``;
  - ``exec:<command>`` runs ``curl`` on the other machine through any command
    that takes a shell line, for example ``exec:ssh laptop``. ``{timeout}`` in
    it becomes the seconds the call may take. The token is then read there from
    :data:`AGENT_TOKEN_FILE`; the server never holds it.

* :func:`serve` is the agent (``cli agent``): one ``POST /run`` at a time,
  ``Authorization: Bearer <token>``. It runs in the user's desktop session so
  that the browser is reachable.

The HTTP link is plain: use it over an encrypted network (WireGuard, Tailscale)
or loopback; the token only keeps other devices of that network out.
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from yap.core import connectors
from yap.core.downloads import runner, saving

URL_ENV = "YAP_AGENT"
TOKEN_ENV = "YAP_AGENT_TOKEN"
DEFAULT_PORT = 8765
EXEC_SCHEME = "exec:"
AGENT_TOKEN_FILE = "~/.config/yap/agent.token"
#: The longest a remote command may run.
EXEC_MAX_TIMEOUT = 600
MAX_BODY = 1024


class RemoteError(RuntimeError):
    """The Browser agent could not be reached or refused the request."""


def configured() -> bool:
    return bool(os.environ.get(URL_ENV))


# ---------------------------------------------------------------- server side


@dataclass
class RemoteBrowser:
    """Client of the Browser agent; plugs into ``run_download`` as agent + collector."""

    url: str
    token: str
    staging: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="pt-")))
    files: list[Path] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> RemoteBrowser | None:
        url = os.environ.get(URL_ENV)
        if not url:
            return None
        token = os.environ.get(TOKEN_ENV, "")
        if not token and not url.startswith(EXEC_SCHEME):
            raise RemoteError(f"{URL_ENV} is set but {TOKEN_ENV} is not")
        return cls(url.rstrip("/"), token)

    def run(
        self, source: str, date_from: date, date_to: date, timeout: float
    ) -> runner.AgentResult:
        body = json.dumps(
            {
                "source": source,
                "date_from": date_from.isoformat(),
                "date_to": date_to.isoformat(),
            }
        ).encode()
        try:
            answer = (
                self._post_exec(body, timeout)
                if self.url.startswith(EXEC_SCHEME)
                else self._post_http(body, timeout)
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read(300).decode(errors="replace")
            return runner.AgentResult(
                "error", f"Browser agent answered {exc.code}: {detail}"
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return runner.AgentResult(
                "error", f"Browser agent unreachable at {self.url}: {exc}"
            )
        if "status" not in answer:
            return runner.AgentResult(
                "error", f"Browser agent refused: {answer.get('error', answer)}"
            )
        self.files = []
        for item in answer.get("files", []):
            name = re.sub(r"[^\w.\- ]", "_", Path(str(item["name"])).name) or "file"
            path = self.staging / name
            path.write_bytes(base64.b64decode(item["data"]))
            self.files.append(path)
        return runner.AgentResult(
            str(answer.get("status", "error")),
            str(answer.get("message", "")),
            str(answer.get("raw", "")),
            answer.get("data") or {},
        )

    def _post_http(self, body: bytes, timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.url}/run",
            data=body,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout + 60) as response:
            return json.load(response)

    def _post_exec(self, body: bytes, timeout: float) -> dict[str, Any]:
        limit = min(EXEC_MAX_TIMEOUT, int(timeout) + 60)
        prefix = shlex.split(
            self.url[len(EXEC_SCHEME) :].replace("{timeout}", str(limit))
        )
        if not prefix:
            raise ValueError(f"{URL_ENV}={EXEC_SCHEME} names no command")
        # The token goes to curl on stdin (printf is a shell builtin), so it
        # never shows in the other machine's process list. The body is not secret.
        command = (
            """printf 'header = "Authorization: Bearer %s"\\n' """
            f'"$(cat {AGENT_TOKEN_FILE})" | '
            f"curl -sS -K - -m {limit - 10} -X POST "
            f"http://127.0.0.1:{DEFAULT_PORT}/run "
            "-H 'Content-Type: application/json' "
            f"--data-raw {shlex.quote(body.decode())}"
        )
        done = subprocess.run(
            [*prefix, command],
            capture_output=True,
            timeout=limit + 30,
            check=False,
        )
        if done.returncode != 0:
            raise OSError(
                f"remote command exited {done.returncode}: {done.stderr[-200:]!r}"
            )
        return json.loads(done.stdout)

    def collect(self, before: set[str], count: int) -> list[Path]:
        del before
        return list(self.files)


# ---------------------------------------------------------------- agent side


def run_job(
    source: str,
    date_from: date,
    date_to: date,
    *,
    agent: runner.AgentRunner | None = None,
    claude: Callable[[], str] | None = None,
    preflight: Callable[[], None] | None = None,
    folders: Any = None,
    watcher: runner.Watcher | None = None,
    collector: Callable[..., list[Path]] = saving.collect,
) -> dict[str, Any]:
    """Run the browser half on this machine; the JSON answer for ``POST /run``."""
    # Resolved here, not as defaults: runner imports this module, so its
    # attributes do not exist yet while this module is being defined.
    agent = agent or runner.run_agent
    claude = claude or runner.find_claude
    reads_values = runner.reads_values_from(source)
    if connectors.download_settings(source).driver == "script":
        return _run_script(source, date_from, date_to)
    try:
        (preflight or (saving.ensure_accessibility if not reads_values else _noop))()
        argv = runner.claude_argv(source, date_from, date_to, claude=claude())
        where = saving.browser_folders() if folders is None else folders
        before = saving.listing(where)
        watch = watcher or (None if reads_values else saving.watch)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(agent, argv, runner.REPO_ROOT, runner.TIMEOUT_SECONDS)
            if watch is not None:
                watch(future.done)
            result = future.result()
        answer: dict[str, Any] = {
            "status": result.status,
            "message": result.message,
            "raw": result.raw,
            "data": dict(result.data),
            "files": [],
        }
        if result.status == "ok" and not reads_values:
            count = connectors.download_settings(source).files
            for path in collector(before, count=count, folder=where)[:count]:
                answer["files"].append(
                    {
                        "name": path.name,
                        "data": base64.b64encode(path.read_bytes()).decode(),
                    }
                )
                path.unlink()
        return answer
    except Exception as exc:  # noqa: BLE001 - the server reports every failure
        return {
            "status": "error",
            "message": f"{type(exc).__name__}: {exc}",
            "files": [],
        }


def _run_script(source: str, date_from: date, date_to: date) -> dict[str, Any]:
    from yap.core.downloads import script

    own = script.ScriptRun(source)
    result = own.run(date_from, date_to, runner.TIMEOUT_SECONDS)
    return {
        "status": result.status,
        "message": result.message,
        "raw": "",
        "data": dict(result.data),
        "files": [
            {"name": p.name, "data": base64.b64encode(p.read_bytes()).decode()}
            for p in own.files
        ],
    }


def _noop() -> None:
    return None


def make_handler(
    token: str, job: Callable[..., dict[str, Any]] = run_job
) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        #: Seconds a socket may stall, so idle connections do not pile up.
        timeout = 120

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            sent = self.headers.get("Authorization", "")
            if not hmac.compare_digest(sent, f"Bearer {token}"):
                return self._send(401, {"error": "bad token"})
            if self.path != "/run":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("bad length")
                request = json.loads(self.rfile.read(length))
                source = request["source"]
                if source not in connectors.downloads():
                    raise ValueError(f"unknown source {source!r}")
                date_from = date.fromisoformat(request["date_from"])
                date_to = date.fromisoformat(request["date_to"])
            except (ValueError, KeyError, TypeError) as exc:
                return self._send(400, {"error": str(exc)})
            # One download at a time: they share the browser and its folder.
            if not lock.acquire(blocking=False):
                return self._send(409, {"error": "a download is already running"})
            try:
                self._send(200, job(source, date_from, date_to))
            finally:
                lock.release()

    return Handler


def serve(host: str, port: int, token: str) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(token))
    try:
        server.serve_forever()
    finally:
        server.server_close()
